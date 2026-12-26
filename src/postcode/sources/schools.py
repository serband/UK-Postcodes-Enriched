"""DfE Get Information About Schools (GIAS) fetcher and Silver builder (England)."""

from __future__ import annotations

import csv
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from scipy.spatial import cKDTree

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

GIAS_URL_TEMPLATE = "https://ea-edubase-api-prod.azurewebsites.net/edubase/downloads/public/edubasealldata{date_str}.csv"
ENGLAND_COUNTRY_CODE = "E92000001"

console = Console()


def _normalize_postcode(pc: str | None) -> str:
    if not pc:
        return ""
    return re.sub(r"\s+", " ", pc.strip().upper())


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _classify_phase(phase_name: str | None) -> str:
    p = (phase_name or "").strip().lower()
    if "middle deemed primary" in p or "primary" in p:
        return "primary"
    if "middle deemed secondary" in p or "secondary" in p:
        return "secondary"
    if "all-through" in p or "all through" in p:
        return "all_through"
    if "nursery" in p:
        return "nursery"
    if "16 plus" in p:
        return "post16"
    return "special_other"


def download_schools(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Discover and download the latest daily DfE GIAS bulk CSV (probes with GET Range; HEAD returns 500)."""
    cfg.ensure_dirs()
    schools_dir = cfg.bronze_dir / "schools"
    schools_dir.mkdir(parents=True, exist_ok=True)
    csv_path = schools_dir / "edubasealldata.csv"

    today = datetime.now(timezone.utc).date()
    chosen_date: str | None = None
    chosen_url: str | None = None

    with httpx.Client(timeout=httpx.Timeout(30.0, read=180.0), follow_redirects=True) as client:
        for offset in range(11):
            ds = (today - timedelta(days=offset)).strftime("%Y%m%d")
            url = GIAS_URL_TEMPLATE.format(date_str=ds)
            try:
                # GIAS returns HTTP 500 on HEAD — probe with GET Range
                with client.stream("GET", url, headers={"Range": "bytes=0-127"}) as resp:
                    if resp.status_code in (200, 206):
                        chosen_date = ds
                        chosen_url = url
                        break
            except Exception:
                continue

        if not chosen_date or not chosen_url:
            raise RuntimeError("Could not find an available DfE GIAS edubasealldata CSV in the last 10 days.")

        if not force and manifest.is_up_to_date("gias_schools", chosen_date, csv_path):
            console.print(f"[green]DfE GIAS schools already up to date[/green] ({chosen_date})")
            return csv_path

        console.print(f"[cyan]Downloading DfE GIAS Schools CSV ({chosen_date})...[/cyan]")
        tmp_path = csv_path.with_suffix(".csv.part")
        try:
            with client.stream("GET", chosen_url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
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
                    task = progress.add_task(f"edubasealldata{chosen_date}.csv", total=total or None)
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))
            tmp_path.replace(csv_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    manifest.record(
        "gias_schools",
        version_id=chosen_date,
        metadata={
            "title": "DfE Get Information About Schools (GIAS)",
            "download_url": chosen_url,
            "file": str(csv_path.relative_to(cfg.bronze_dir)),
            "size_bytes": csv_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved DfE GIAS archive:[/green] {csv_path} ({csv_path.stat().st_size / 1_048_576:.1f} MB)")
    return csv_path


def _load_open_schools(csv_path: Path, pc_coords: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Parse GIAS CSV (cp1252) and return (eastings, northings, phases, pupils) for open schools."""
    xs: list[float] = []
    ys: list[float] = []
    phases: list[str] = []
    pupils_list: list[float] = []

    with csv_path.open("r", encoding="cp1252", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status_code = (row.get("EstablishmentStatus (code)") or "").strip()
            status_name = (row.get("EstablishmentStatus (name)") or "").strip().lower()
            if status_code not in {"1", "3"} and not status_name.startswith("open"):
                continue

            e = _parse_float(row.get("Easting"))
            n = _parse_float(row.get("Northing"))
            if e is None or n is None or not (0.0 < e < 700_000.0 and 0.0 < n < 1_300_000.0):
                pc = _normalize_postcode(row.get("Postcode"))
                fallback = pc_coords.get(pc)
                if fallback is None:
                    continue
                e, n = fallback

            num_pupils = _parse_float(row.get("NumberOfPupils"))
            cap = _parse_float(row.get("SchoolCapacity"))
            if num_pupils is not None and num_pupils > 0:
                pup = num_pupils
            elif cap is not None and cap > 0:
                pup = cap
            else:
                pup = 0.0

            xs.append(e)
            ys.append(n)
            phases.append(_classify_phase(row.get("PhaseOfEducation (name)")))
            pupils_list.append(pup)

    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        phases,
        np.asarray(pupils_list, dtype=np.float64),
    )


def build_schools_silver(cfg: PipelineConfig, csv_path: Path) -> Path:
    """Build England school proximity, count, and pupil-capacity features via chunked cKDTree."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    schema_cols = pl.read_parquet_schema(onspd_path).names()
    load_cols = ["postcode", "easting", "northing"]
    has_country = "country_code" in schema_cols
    if has_country:
        load_cols.append("country_code")

    spine = pl.read_parquet(onspd_path, columns=load_cols)
    n_pc = spine.height
    eastings = spine["easting"].to_numpy().astype(np.float64)
    northings = spine["northing"].to_numpy().astype(np.float64)
    if has_country:
        is_eng = (spine["country_code"] == ENGLAND_COUNTRY_CODE).fill_null(False).to_numpy()
    else:
        is_eng = np.ones(n_pc, dtype=bool)

    pc_coords: dict[str, tuple[float, float]] = {}
    for pc, e, n in zip(spine["postcode"].to_list(), eastings, northings):
        if np.isfinite(e) and np.isfinite(n):
            pc_coords[pc] = (float(e), float(n))

    sx, sy, phases, pupils = _load_open_schools(csv_path, pc_coords)
    console.print(f"[cyan]Loaded {len(sx):,} open DfE GIAS schools with valid BNG coordinates[/cyan]")

    # Preallocate nullable outputs (non-England remains None/NaN)
    dist_nearest = np.full(n_pc, np.nan, dtype=np.float64)
    nearest_phase: list[str | None] = [None] * n_pc
    nearest_pupils = np.full(n_pc, np.nan, dtype=np.float64)
    dist_primary = np.full(n_pc, np.nan, dtype=np.float64)
    dist_secondary = np.full(n_pc, np.nan, dtype=np.float64)
    cnt_500 = np.full(n_pc, -1, dtype=np.int32)
    cnt_1000 = np.full(n_pc, -1, dtype=np.int32)
    pup_500 = np.full(n_pc, np.nan, dtype=np.float64)
    pup_1000 = np.full(n_pc, np.nan, dtype=np.float64)
    prim_1000 = np.full(n_pc, -1, dtype=np.int32)
    sec_1000 = np.full(n_pc, -1, dtype=np.int32)

    eng_indices = np.flatnonzero(is_eng)
    if len(eng_indices) > 0 and len(sx) > 0:
        eng_xy = np.column_stack((eastings[eng_indices], northings[eng_indices]))
        all_xy = np.column_stack((sx, sy))
        phases_arr = np.asarray(phases, dtype=object)

        is_prim = np.asarray([p in {"primary", "all_through"} for p in phases], dtype=bool)
        is_sec = np.asarray([p in {"secondary", "all_through"} for p in phases], dtype=bool)

        tree_all = cKDTree(all_xy)
        d_all, i_all = tree_all.query(eng_xy, k=1, workers=-1)
        dist_nearest[eng_indices] = np.round(d_all, 1)
        nearest_pupils[eng_indices] = np.round(pupils[i_all], 0)
        for pos, gi in enumerate(eng_indices):
            nearest_phase[gi] = str(phases_arr[i_all[pos]])

        if np.any(is_prim):
            tree_prim = cKDTree(all_xy[is_prim])
            d_p, _ = tree_prim.query(eng_xy, k=1, workers=-1)
            dist_primary[eng_indices] = np.round(d_p, 1)
        if np.any(is_sec):
            tree_sec = cKDTree(all_xy[is_sec])
            d_s, _ = tree_sec.query(eng_xy, k=1, workers=-1)
            dist_secondary[eng_indices] = np.round(d_s, 1)

        # Initialize England counts to 0 before radius aggregation
        cnt_500[eng_indices] = 0
        cnt_1000[eng_indices] = 0
        pup_500[eng_indices] = 0.0
        pup_1000[eng_indices] = 0.0
        prim_1000[eng_indices] = 0
        sec_1000[eng_indices] = 0

        chunk_size = 50_000
        for start in range(0, len(eng_indices), chunk_size):
            end = min(start + chunk_size, len(eng_indices))
            sub_xy = eng_xy[start:end]
            sub_gi = eng_indices[start:end]
            nbrs_1000 = tree_all.query_ball_point(sub_xy, r=1000.0, workers=-1)
            for offset, idxs in enumerate(nbrs_1000):
                if not idxs:
                    continue
                gi = int(sub_gi[offset])
                idx_arr = np.asarray(idxs, dtype=np.int32)
                cnt_1000[gi] = len(idx_arr)
                pup_1000[gi] = float(pupils[idx_arr].sum())
                prim_1000[gi] = int(is_prim[idx_arr].sum())
                sec_1000[gi] = int(is_sec[idx_arr].sum())

                dx = all_xy[idx_arr, 0] - sub_xy[offset, 0]
                dy = all_xy[idx_arr, 1] - sub_xy[offset, 1]
                m500 = (dx * dx + dy * dy) <= 250_000.0
                if np.any(m500):
                    i500 = idx_arr[m500]
                    cnt_500[gi] = len(i500)
                    pup_500[gi] = float(pupils[i500].sum())

    def _nullable_i32(arr: np.ndarray) -> pl.Series:
        return pl.Series(arr).replace(-1, None).cast(pl.Int32)

    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            "gias_dist_nearest_school_m": dist_nearest,
            "gias_nearest_school_phase": pl.Series(nearest_phase, dtype=pl.String),
            "gias_nearest_school_pupils": nearest_pupils,
            "gias_dist_nearest_primary_m": dist_primary,
            "gias_dist_nearest_secondary_m": dist_secondary,
            "gias_schools_500m": _nullable_i32(cnt_500),
            "gias_schools_1000m": _nullable_i32(cnt_1000),
            "gias_pupils_500m": np.round(pup_500, 0),
            "gias_pupils_1000m": np.round(pup_1000, 0),
            "gias_primary_schools_1000m": _nullable_i32(prim_1000),
            "gias_secondary_schools_1000m": _nullable_i32(sec_1000),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    silver_path = cfg.silver_dir / "schools.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver DfE GIAS school features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features; England={len(eng_indices):,})"
    )
    return silver_path


def run_schools(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    csv_path = download_schools(cfg, manifest, force=force)
    return build_schools_silver(cfg, csv_path)
