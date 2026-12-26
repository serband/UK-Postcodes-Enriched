"""DfT Annual Average Daily Flow (AADF) Traffic Counts — cKDTree scalable to 1.8M postcodes."""

from __future__ import annotations

import zipfile
from pathlib import Path

import duckdb
import httpx
import numpy as np
import polars as pl
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from scipy.spatial import cKDTree

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

AADF_ZIP_URL = "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/data-gov-uk/dft_traffic_counts_aadf.zip"

console = Console()


def download_aadf(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Download the official DfT AADF GB traffic counts ZIP if newer than manifest."""
    cfg.ensure_dirs()
    aadf_dir = cfg.bronze_dir / "aadf"
    aadf_dir.mkdir(parents=True, exist_ok=True)
    zip_path = aadf_dir / "dft_traffic_counts_aadf.zip"

    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        head = client.head(AADF_ZIP_URL)
        head.raise_for_status()
        version_id = (head.headers.get("etag") or head.headers.get("last-modified") or "").strip('"')
        last_modified = head.headers.get("last-modified", "")

        if not force and version_id and manifest.is_up_to_date("aadf", version_id, zip_path):
            console.print(f"[green]DfT AADF already up to date[/green] ({last_modified})")
            return zip_path

        console.print("[cyan]Downloading DfT AADF Traffic Counts (GB, ~19.5 MB)...[/cyan]")
        tmp_path = zip_path.with_suffix(".zip.part")
        with client.stream("GET", AADF_ZIP_URL) as resp:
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
                task = progress.add_task(zip_path.name, total=total or None)
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    tmp_path.replace(zip_path)
    manifest.record(
        "aadf",
        version_id=version_id or last_modified,
        metadata={
            "title": "DfT Road Traffic Counts (AADF)",
            "last_modified": last_modified,
            "download_url": AADF_ZIP_URL,
            "file": str(zip_path.relative_to(cfg.bronze_dir)),
            "size_bytes": zip_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved DfT AADF archive:[/green] {zip_path}")
    return zip_path


def build_aadf_silver(cfg: PipelineConfig, zip_path: Path) -> Path:
    """Extract latest-year AADF per count point and compute traffic volume using chunked cKDTree."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    extract_dir = cfg.bronze_dir / "aadf" / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("No CSV found inside DfT AADF ZIP archive.")
        extracted_csv = Path(zf.extract(csv_members[0], path=extract_dir))

    schema_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in schema_cols
    load_cols = ["postcode", "easting", "northing"] + (["country_code"] if has_country else [])
    spine = pl.read_parquet(onspd_path, columns=load_cols)
    eastings = spine["easting"].to_numpy().astype(np.float64)
    northings = spine["northing"].to_numpy().astype(np.float64)
    n_pc = spine.height
    if has_country:
        is_gb = (spine["country_code"] != "N92000002").fill_null(True).to_numpy()
    else:
        is_gb = np.ones(n_pc, dtype=bool)
    gb_idx = np.flatnonzero(is_gb)

    pad = 5000.0
    gb_e = eastings[gb_idx] if len(gb_idx) else eastings
    gb_n = northings[gb_idx] if len(gb_idx) else northings
    min_e, max_e = float(gb_e.min()) - pad, float(gb_e.max()) + pad
    min_n, max_n = float(gb_n.min()) - pad, float(gb_n.max()) + pad

    con = duckdb.connect()
    try:
        cp_df = pl.from_arrow(
            con.sql(
                f"""
                WITH ranked AS (
                    SELECT
                        count_point_id,
                        TRY_CAST(year AS INTEGER) AS yr,
                        TRY_CAST(easting AS DOUBLE) AS easting,
                        TRY_CAST(northing AS DOUBLE) AS northing,
                        COALESCE(TRY_CAST(all_motor_vehicles AS DOUBLE), 0.0) AS motor_veh,
                        COALESCE(TRY_CAST(all_hgvs AS DOUBLE), 0.0) AS hgvs,
                        COALESCE(TRY_CAST(pedal_cycles AS DOUBLE), 0.0) AS cycles,
                        COALESCE(TRY_CAST(two_wheeled_motor_vehicles AS DOUBLE), 0.0) AS motos,
                        ROW_NUMBER() OVER (
                            PARTITION BY count_point_id
                            ORDER BY TRY_CAST(year AS INTEGER) DESC
                        ) AS rn
                    FROM read_csv_auto('{extracted_csv.as_posix()}', all_varchar=true, header=true)
                    WHERE TRY_CAST(easting AS DOUBLE) BETWEEN {min_e} AND {max_e}
                      AND TRY_CAST(northing AS DOUBLE) BETWEEN {min_n} AND {max_n}
                )
                SELECT
                    count_point_id,
                    yr,
                    easting,
                    northing,
                    motor_veh,
                    hgvs,
                    CASE WHEN motor_veh > 0 THEN hgvs / motor_veh ELSE 0.0 END AS hgv_share,
                    cycles,
                    motos
                FROM ranked
                WHERE rn = 1
                """
            ).to_arrow_table()
        )
    finally:
        con.close()

    console.print(f"[cyan]Loaded {cp_df.height:,} DfT AADF count points in bbox (+5 km)[/cyan]")

    nearest_dist = np.full(n_pc, np.nan, dtype=np.float64)
    nearest_mv = np.full(n_pc, np.nan, dtype=np.float64)
    nearest_hgv_sh = np.full(n_pc, np.nan, dtype=np.float64)
    nearest_cyc = np.full(n_pc, np.nan, dtype=np.float64)
    nearest_moto = np.full(n_pc, np.nan, dtype=np.float64)

    cp_cnt_1000 = np.full(n_pc, -1, dtype=np.int32)
    max_mv_1000 = np.full(n_pc, np.nan, dtype=np.float64)
    mean_mv_1000 = np.full(n_pc, np.nan, dtype=np.float64)
    tot_cyc_1000 = np.full(n_pc, np.nan, dtype=np.float64)
    max_mv_3000 = np.full(n_pc, np.nan, dtype=np.float64)
    mean_hgv_sh_3000 = np.full(n_pc, np.nan, dtype=np.float64)

    if cp_df.height > 0 and len(gb_idx) > 0:
        cp_cnt_1000[gb_idx] = 0
        tot_cyc_1000[gb_idx] = 0.0

        cp_xy = np.column_stack((cp_df["easting"].to_numpy(), cp_df["northing"].to_numpy()))
        tree = cKDTree(cp_xy)
        mv_arr = cp_df["motor_veh"].to_numpy()
        hgv_sh_arr = cp_df["hgv_share"].to_numpy()
        cyc_arr = cp_df["cycles"].to_numpy()
        moto_arr = cp_df["motos"].to_numpy()

        pc_xy = np.column_stack((eastings[gb_idx], northings[gb_idx]))
        d_gb, n_idx = tree.query(pc_xy, k=1, workers=-1)
        nearest_dist[gb_idx] = d_gb
        nearest_mv[gb_idx] = mv_arr[n_idx]
        nearest_hgv_sh[gb_idx] = hgv_sh_arr[n_idx]
        nearest_cyc[gb_idx] = cyc_arr[n_idx]
        nearest_moto[gb_idx] = moto_arr[n_idx]

        chunk_size = 50_000
        for start in range(0, len(gb_idx), chunk_size):
            end = min(start + chunk_size, len(gb_idx))
            sub_xy = pc_xy[start:end]
            sub_gi = gb_idx[start:end]
            nbrs_3000 = tree.query_ball_point(sub_xy, r=3000.0, workers=-1)
            for offset, idxs in enumerate(nbrs_3000):
                if not idxs:
                    continue
                gi = int(sub_gi[offset])
                idx_arr = np.asarray(idxs, dtype=np.int32)
                max_mv_3000[gi] = float(mv_arr[idx_arr].max())
                mean_hgv_sh_3000[gi] = float(hgv_sh_arr[idx_arr].mean())

                dx = cp_xy[idx_arr, 0] - sub_xy[offset, 0]
                dy = cp_xy[idx_arr, 1] - sub_xy[offset, 1]
                m1000 = (dx * dx + dy * dy) <= 1_000_000.0
                if np.any(m1000):
                    i1000 = idx_arr[m1000]
                    cp_cnt_1000[gi] = len(i1000)
                    max_mv_1000[gi] = float(mv_arr[i1000].max())
                    mean_mv_1000[gi] = float(mv_arr[i1000].mean())
                    tot_cyc_1000[gi] = float(cyc_arr[i1000].sum())

    max_mv_1000_filled = np.where(np.isnan(max_mv_1000), nearest_mv, max_mv_1000)
    mean_mv_1000_filled = np.where(np.isnan(mean_mv_1000), nearest_mv, mean_mv_1000)

    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            "aadf_nearest_dist_m": np.round(nearest_dist, 1),
            "aadf_nearest_motor_vehicles": np.round(nearest_mv, 0),
            "aadf_nearest_hgv_share": np.round(nearest_hgv_sh, 4),
            "aadf_nearest_pedal_cycles": np.round(nearest_cyc, 0),
            "aadf_nearest_motorcycles": np.round(nearest_moto, 0),
            "aadf_count_points_1000m": pl.Series(cp_cnt_1000).replace(-1, None).cast(pl.Int32),
            "aadf_max_motor_vehicles_1000m": np.round(max_mv_1000_filled, 0),
            "aadf_mean_motor_vehicles_1000m": np.round(mean_mv_1000_filled, 0),
            "aadf_total_pedal_cycles_1000m": np.round(tot_cyc_1000, 0),
            "aadf_max_motor_vehicles_3000m": np.round(max_mv_3000, 0),
            "aadf_mean_hgv_share_3000m": np.round(mean_hgv_sh_3000, 4),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    silver_path = cfg.silver_dir / "aadf.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver AADF features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features)"
    )
    return silver_path


def run_aadf(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    zip_path = download_aadf(cfg, manifest, force=force)
    return build_aadf_silver(cfg, zip_path)
