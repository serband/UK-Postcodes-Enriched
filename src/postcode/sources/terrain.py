"""OS Terrain 50 (50m GB Digital Terrain Model) downloader and Silver elevation/slope builder."""

from __future__ import annotations

import io
import math
import re
import zipfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

OS_TERRAIN50_API = "https://api.os.uk/downloads/v1/products/Terrain50/downloads"

console = Console()

# Standard OS National Grid 100 km square lookup (e100k in 0..6, n100k in 0..12)
_OS_GRID_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 25 letters (no 'I')


def _bng_to_10km_tile(e_10k: int, n_10k: int) -> str | None:
    """Convert 10 km BNG indices (e // 10000, n // 10000) to OS tile code like 'TQ35'."""
    e100, e10 = divmod(e_10k, 10)
    n100, n10 = divmod(n_10k, 10)
    if not (0 <= e100 <= 6 and 0 <= n100 <= 12):
        return None
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    l2 = (19 - n100) * 5 % 25 + e100 % 5
    if not (0 <= l1 < 25 and 0 <= l2 < 25):
        return None
    return f"{_OS_GRID_LETTERS[l1]}{_OS_GRID_LETTERS[l2]}{e10}{n10}"


def download_terrain50(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Download the official OS Terrain 50 GB ASCII Grid ZIP if newer than manifest."""
    cfg.ensure_dirs()
    t_dir = cfg.bronze_dir / "terrain50"
    t_dir.mkdir(parents=True, exist_ok=True)
    zip_path = t_dir / "terr50_gagg_gb.zip"

    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        resp = client.get(OS_TERRAIN50_API)
        resp.raise_for_status()
        items = resp.json()

        chosen = None
        for item in items:
            if item.get("area") == "GB" and "ASCII Grid" in str(item.get("format", "")):
                chosen = item
                break
        if not chosen:
            raise RuntimeError("Could not locate OS Terrain 50 GB ASCII Grid download from OS Data Hub API.")

        url = chosen["url"]
        version_id = str(chosen.get("md5") or chosen.get("size") or "latest")

        if not force and manifest.is_up_to_date("terrain50", version_id, zip_path):
            console.print(f"[green]OS Terrain 50 already up to date[/green] ({zip_path.name})")
            return zip_path

        console.print("[cyan]Downloading OS Terrain 50 (GB 50m ASCII Grid, ~161 MB)...[/cyan]")
        tmp_path = zip_path.with_suffix(".zip.part")
        with client.stream("GET", url) as dl:
            dl.raise_for_status()
            total = int(dl.headers.get("content-length", 0)) or int(chosen.get("size", 0))
            with (
                tmp_path.open("wb") as f,
                Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    console=console,
                ) as progress,
            ):
                task = progress.add_task(zip_path.name, total=total or None)
                for chunk in dl.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    tmp_path.replace(zip_path)
    manifest.record(
        "terrain50",
        version_id=version_id,
        metadata={
            "title": "OS Terrain 50 (GB 50m DTM)",
            "download_url": url,
            "file": str(zip_path.relative_to(cfg.bronze_dir)),
            "size_bytes": zip_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved OS Terrain 50 archive:[/green] {zip_path}")
    return zip_path


def _parse_asc_grid(raw_text: str) -> tuple[float, float, float, np.ndarray]:
    """Parse an Esri ASCII Grid (.asc) into (xllcorner, yllcorner, cellsize, 2D float array north-up)."""
    lines = raw_text.splitlines()
    header: dict[str, float] = {}
    data_start = 0
    for idx, line in enumerate(lines[:10]):
        parts = line.strip().split()
        if len(parts) == 2 and parts[0].replace("_", "").isalpha():
            header[parts[0].lower()] = float(parts[1])
            data_start = idx + 1
        else:
            break
    nrows = int(header["nrows"])
    ncols = int(header["ncols"])
    xll = header["xllcorner"]
    yll = header["yllcorner"]
    cell = header["cellsize"]
    nodata = header.get("nodata_value", -9999.0)

    arr = np.loadtxt(io.StringIO("\n".join(lines[data_start:])), dtype=np.float64)
    if arr.shape != (nrows, ncols):
        arr = arr.reshape((nrows, ncols))
    arr[arr == nodata] = np.nan
    return xll, yll, cell, arr


def build_terrain_silver(cfg: PipelineConfig, zip_path: Path) -> Path:
    """Process OS Terrain 50 in 100 km OS grid chunks so full GB runs in <100 MB RAM."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    schema_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in schema_cols
    load_cols = ["postcode", "easting", "northing"] + (["country_code"] if has_country else [])
    spine = pl.read_parquet(onspd_path, columns=load_cols)
    eastings = spine["easting"].to_numpy().astype(np.float64)
    northings = spine["northing"].to_numpy().astype(np.float64)
    n_pc = spine.height
    is_gb = (spine["country_code"] != "N92000002").fill_null(True).to_numpy() if has_country else np.ones(n_pc, dtype=bool)

    elev_out = np.full(n_pc, np.nan, dtype=np.float64)
    slope_deg_out = np.full(n_pc, np.nan, dtype=np.float64)
    slope_pct_out = np.full(n_pc, np.nan, dtype=np.float64)
    slope_max_250 = np.full(n_pc, np.nan, dtype=np.float64)
    relief_250 = np.full(n_pc, np.nan, dtype=np.float64)
    rel_elev_500 = np.full(n_pc, np.nan, dtype=np.float64)

    cell_m = 50.0
    tile_px = 200  # 10,000m / 50m

    # Precompute circular kernel masks (250m = 5 cells, 500m = 10 cells)
    r250 = 5
    yy5, xx5 = np.ogrid[-r250 : r250 + 1, -r250 : r250 + 1]
    mask_250 = (xx5 * xx5 + yy5 * yy5) <= r250 * r250

    r500 = 10
    yy10, xx10 = np.ogrid[-r500 : r500 + 1, -r500 : r500 + 1]
    mask_500 = (xx10 * xx10 + yy10 * yy10) <= r500 * r500

    # Group GB postcodes only by 100 km square (OS Terrain 50 excludes Northern Ireland)
    sq_e = np.floor(eastings / 100_000.0).astype(np.int32)
    sq_n = np.floor(northings / 100_000.0).astype(np.int32)
    sq_keys = np.where(is_gb, sq_e * 100 + sq_n, -1)
    unique_sqs = [k for k in np.unique(sq_keys) if k >= 0]

    with zipfile.ZipFile(zip_path, "r") as outer_zf:
        member_map: dict[str, str] = {}
        for name in outer_zf.namelist():
            m = re.search(r"/([a-z]{2}\d{2})_OST50GRID_.*\.zip$", name, re.IGNORECASE)
            if m:
                member_map[m.group(1).upper()] = name

        console.print(f"[cyan]Processing OS Terrain 50 across {len(unique_sqs)} 100 km grid square(s)...[/cyan]")
        for sq_key in unique_sqs:
            pc_indices = np.flatnonzero(sq_keys == sq_key)
            sub_e = eastings[pc_indices]
            sub_n = northings[pc_indices]

            # Only stitch the 10 km tiles needed for this 100 km square (+ 1 km halo)
            pad = 1000.0
            min_e10 = int(math.floor((float(sub_e.min()) - pad) / 10000.0))
            max_e10 = int(math.floor((float(sub_e.max()) + pad) / 10000.0))
            min_n10 = int(math.floor((float(sub_n.min()) - pad) / 10000.0))
            max_n10 = int(math.floor((float(sub_n.max()) + pad) / 10000.0))

            n_cols_total = (max_e10 - min_e10 + 1) * tile_px
            n_rows_total = (max_n10 - min_n10 + 1) * tile_px
            dem = np.full((n_rows_total, n_cols_total), np.nan, dtype=np.float32)
            origin_e = min_e10 * 10000.0
            origin_n = min_n10 * 10000.0

            loaded_any = False
            for e10 in range(min_e10, max_e10 + 1):
                for n10 in range(min_n10, max_n10 + 1):
                    code = _bng_to_10km_tile(e10, n10)
                    if not code:
                        continue
                    member = member_map.get(code.upper())
                    if not member:
                        continue
                    inner_bytes = outer_zf.read(member)
                    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zf:
                        asc_names = [n for n in inner_zf.namelist() if n.lower().endswith(".asc")]
                        if not asc_names:
                            continue
                        raw_txt = inner_zf.read(asc_names[0]).decode("utf-8", errors="ignore")
                        _, _, _, tile_arr = _parse_asc_grid(raw_txt)
                        r0 = (n10 - min_n10) * tile_px
                        c0 = (e10 - min_e10) * tile_px
                        dem[r0 : r0 + tile_px, c0 : c0 + tile_px] = tile_arr[::-1, :].astype(np.float32)
                        loaded_any = True

            if not loaded_any:
                continue

            dz_dn, dz_de = np.gradient(dem, cell_m)
            grad_mag = np.hypot(dz_de, dz_dn)
            slope_deg_grid = np.degrees(np.arctan(grad_mag))
            slope_pct_grid = 100.0 * grad_mag

            # Vectorized focal stats over this 100 km tile? Or fast loop over sub-indices (only ~30k/square)
            for idx_pos, gi in enumerate(pc_indices):
                fc = (sub_e[idx_pos] - origin_e) / cell_m - 0.5
                fr = (sub_n[idx_pos] - origin_n) / cell_m - 0.5
                ci = int(round(fc))
                ri = int(round(fr))
                if not (0 <= ri < n_rows_total and 0 <= ci < n_cols_total):
                    continue

                c0 = int(math.floor(fc))
                r0 = int(math.floor(fr))
                if 0 <= r0 < n_rows_total - 1 and 0 <= c0 < n_cols_total - 1:
                    dc = fc - c0
                    dr = fr - r0
                    v00 = dem[r0, c0]
                    v10 = dem[r0, c0 + 1]
                    v01 = dem[r0 + 1, c0]
                    v11 = dem[r0 + 1, c0 + 1]
                    if not (np.isnan(v00) or np.isnan(v10) or np.isnan(v01) or np.isnan(v11)):
                        elev_out[gi] = float(
                            v00 * (1 - dc) * (1 - dr)
                            + v10 * dc * (1 - dr)
                            + v01 * (1 - dc) * dr
                            + v11 * dc * dr
                        )
                    else:
                        elev_out[gi] = float(dem[ri, ci])
                else:
                    elev_out[gi] = float(dem[ri, ci])

                slope_deg_out[gi] = float(slope_deg_grid[ri, ci])
                slope_pct_out[gi] = float(slope_pct_grid[ri, ci])

                if r250 <= ri < n_rows_total - r250 and r250 <= ci < n_cols_total - r250:
                    win_s = slope_deg_grid[ri - r250 : ri + r250 + 1, ci - r250 : ci + r250 + 1][mask_250]
                    win_e = dem[ri - r250 : ri + r250 + 1, ci - r250 : ci + r250 + 1][mask_250]
                    if not np.all(np.isnan(win_s)):
                        slope_max_250[gi] = float(np.nanmax(win_s))
                    if not np.all(np.isnan(win_e)):
                        relief_250[gi] = float(np.nanmax(win_e) - np.nanmin(win_e))

                if r500 <= ri < n_rows_total - r500 and r500 <= ci < n_cols_total - r500:
                    win_e5 = dem[ri - r500 : ri + r500 + 1, ci - r500 : ci + r500 + 1][mask_500]
                    if not np.all(np.isnan(win_e5)) and not np.isnan(elev_out[gi]):
                        rel_elev_500[gi] = float(elev_out[gi] - np.nanmean(win_e5))

    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            "terrain_elevation_m": np.round(elev_out, 1),
            "terrain_slope_deg": np.round(slope_deg_out, 2),
            "terrain_slope_pct": np.round(slope_pct_out, 1),
            "terrain_slope_max_250m_deg": np.round(slope_max_250, 2),
            "terrain_relief_250m_m": np.round(relief_250, 1),
            "terrain_relative_elev_500m_m": np.round(rel_elev_500, 1),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    silver_path = cfg.silver_dir / "terrain.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver Terrain 50 features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features)"
    )
    return silver_path


def run_terrain(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    zip_path = download_terrain50(cfg, manifest, force=force)
    return build_terrain_silver(cfg, zip_path)
