"""DfT STATS19 Road Traffic Collisions & Casualties (last 5 years) — cKDTree scalable to 1.8M postcodes."""

from __future__ import annotations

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

STATS19_URLS = {
    "collision": "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-last-5-years.csv",
    "casualty": "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-casualty-last-5-years.csv",
}

console = Console()


def download_stats19(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> dict[str, Path]:
    """Download DfT STATS19 last-5-years collision and casualty CSVs if newer than manifest."""
    cfg.ensure_dirs()
    s19_dir = cfg.bronze_dir / "stats19"
    s19_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for kind, url in STATS19_URLS.items():
            csv_path = s19_dir / f"stats19_{kind}_last_5_years.csv"
            source_key = f"stats19:{kind}"

            probe = client.get(url, headers={"Range": "bytes=0-0"})
            probe.raise_for_status()
            content_range = probe.headers.get("content-range", "")
            total_size = content_range.split("/")[-1] if "/" in content_range else probe.headers.get("content-length", "")
            version_id = (probe.headers.get("etag") or total_size or "latest").strip('"')

            if not force and version_id and manifest.is_up_to_date(source_key, version_id, csv_path):
                console.print(f"[green]STATS19 {kind} already up to date[/green] ({csv_path.name})")
                paths[kind] = csv_path
                continue

            console.print(f"[cyan]Downloading DfT STATS19 {kind} (last 5 years)...[/cyan]")
            tmp_path = csv_path.with_suffix(".csv.part")
            with client.stream("GET", url) as resp:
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
                    task = progress.add_task(csv_path.name, total=total or None)
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))

            tmp_path.replace(csv_path)
            manifest.record(
                source_key,
                version_id=version_id,
                metadata={
                    "title": f"DfT STATS19 {kind.title()} (Last 5 Years)",
                    "download_url": url,
                    "file": str(csv_path.relative_to(cfg.bronze_dir)),
                    "size_bytes": csv_path.stat().st_size,
                },
            )
            console.print(f"[green]Saved STATS19 {kind}:[/green] {csv_path}")
            paths[kind] = csv_path

    return paths


def build_stats19_silver(cfg: PipelineConfig, paths: dict[str, Path]) -> Path:
    """Compute 5-year collision, KSI, junction, dark/wet, and VRU casualty features using chunked cKDTree."""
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
    if has_country:
        is_gb = (spine["country_code"] != "N92000002").fill_null(True).to_numpy()
    else:
        is_gb = np.ones(n_pc, dtype=bool)
    gb_idx = np.flatnonzero(is_gb)

    pad = 2500.0
    gb_e = eastings[gb_idx] if len(gb_idx) else eastings
    gb_n = northings[gb_idx] if len(gb_idx) else northings
    min_e, max_e = float(gb_e.min()) - pad, float(gb_e.max()) + pad
    min_n, max_n = float(gb_n.min()) - pad, float(gb_n.max()) + pad

    col_csv = paths["collision"].as_posix()
    cas_csv = paths["casualty"].as_posix()

    con = duckdb.connect()
    try:
        acc_df = pl.from_arrow(
            con.sql(
                f"""
                WITH cas_agg AS (
                    SELECT
                        collision_index,
                        SUM(CASE WHEN TRY_CAST(casualty_type AS INTEGER) = 0 THEN 1 ELSE 0 END)::INTEGER AS ped_cas,
                        SUM(CASE WHEN TRY_CAST(casualty_type AS INTEGER) = 1 THEN 1 ELSE 0 END)::INTEGER AS cyc_cas,
                        SUM(CASE WHEN TRY_CAST(casualty_type AS INTEGER) IN (0, 1, 2, 3, 4, 5, 22, 23, 97) THEN 1 ELSE 0 END)::INTEGER AS vru_cas
                    FROM read_csv_auto('{cas_csv}', all_varchar=true, header=true)
                    GROUP BY collision_index
                )
                SELECT
                    TRY_CAST(c.location_easting_osgr AS DOUBLE) AS easting,
                    TRY_CAST(c.location_northing_osgr AS DOUBLE) AS northing,
                    (TRY_CAST(c.collision_severity AS INTEGER) IN (1, 2))::INTEGER AS is_ksi,
                    (TRY_CAST(c.number_of_vehicles AS INTEGER) >= 2)::INTEGER AS is_multi_veh,
                    (TRY_CAST(c.junction_detail AS INTEGER) > 0)::INTEGER AS is_junction,
                    (TRY_CAST(c.light_conditions AS INTEGER) IN (4, 5, 6, 7))::INTEGER AS is_dark,
                    (TRY_CAST(c.road_surface_conditions AS INTEGER) IN (2, 3, 4))::INTEGER AS is_wet_icy,
                    COALESCE(k.ped_cas, 0)::INTEGER AS ped_cas,
                    COALESCE(k.cyc_cas, 0)::INTEGER AS cyc_cas,
                    COALESCE(k.vru_cas, 0)::INTEGER AS vru_cas
                FROM read_csv_auto('{col_csv}', all_varchar=true, header=true) c
                LEFT JOIN cas_agg k ON c.collision_index = k.collision_index
                WHERE TRY_CAST(c.location_easting_osgr AS DOUBLE) BETWEEN {min_e} AND {max_e}
                  AND TRY_CAST(c.location_northing_osgr AS DOUBLE) BETWEEN {min_n} AND {max_n}
                """
            ).to_arrow_table()
        )
    finally:
        con.close()

    console.print(f"[cyan]Loaded {acc_df.height:,} STATS19 collisions in bbox (+2.5 km)[/cyan]")

    col_500 = np.full(n_pc, -1, dtype=np.int32)
    col_1000 = np.full(n_pc, -1, dtype=np.int32)
    col_2000 = np.full(n_pc, -1, dtype=np.int32)
    ksi_500 = np.full(n_pc, -1, dtype=np.int32)
    ksi_1000 = np.full(n_pc, -1, dtype=np.int32)
    ksi_2000 = np.full(n_pc, -1, dtype=np.int32)
    multi_1000 = np.full(n_pc, -1, dtype=np.int32)
    jct_1000 = np.full(n_pc, -1, dtype=np.int32)
    dark_1000 = np.full(n_pc, -1, dtype=np.int32)
    wet_1000 = np.full(n_pc, -1, dtype=np.int32)
    ped_500 = np.full(n_pc, -1, dtype=np.int32)
    ped_1000 = np.full(n_pc, -1, dtype=np.int32)
    cyc_1000 = np.full(n_pc, -1, dtype=np.int32)
    vru_1000 = np.full(n_pc, -1, dtype=np.int32)
    dist_nearest = np.full(n_pc, np.nan, dtype=np.float64)

    if acc_df.height > 0 and len(gb_idx) > 0:
        for arr in (
            col_500, col_1000, col_2000, ksi_500, ksi_1000, ksi_2000,
            multi_1000, jct_1000, dark_1000, wet_1000, ped_500, ped_1000, cyc_1000, vru_1000,
        ):
            arr[gb_idx] = 0

        acc_xy = np.column_stack((acc_df["easting"].to_numpy(), acc_df["northing"].to_numpy()))
        tree = cKDTree(acc_xy)

        w_ksi = acc_df["is_ksi"].to_numpy()
        w_multi = acc_df["is_multi_veh"].to_numpy()
        w_jct = acc_df["is_junction"].to_numpy()
        w_dark = acc_df["is_dark"].to_numpy()
        w_wet = acc_df["is_wet_icy"].to_numpy()
        w_ped = acc_df["ped_cas"].to_numpy()
        w_cyc = acc_df["cyc_cas"].to_numpy()
        w_vru = acc_df["vru_cas"].to_numpy()

        pc_xy = np.column_stack((eastings[gb_idx], northings[gb_idx]))
        d_gb, _ = tree.query(pc_xy, k=1, workers=-1)
        dist_nearest[gb_idx] = d_gb

        # Process in chunks to keep memory flat across 1.8M postcodes
        chunk_size = 50_000
        for start in range(0, len(gb_idx), chunk_size):
            end = min(start + chunk_size, len(gb_idx))
            sub_xy = pc_xy[start:end]
            sub_gi = gb_idx[start:end]

            # Single 2000m ball query per chunk, then filter by exact squared distance for 500m / 1000m / 2000m
            nbrs_2000 = tree.query_ball_point(sub_xy, r=2000.0, workers=-1)
            for offset, idxs in enumerate(nbrs_2000):
                if not idxs:
                    continue
                gi = int(sub_gi[offset])
                idx_arr = np.asarray(idxs, dtype=np.int32)
                col_2000[gi] = len(idx_arr)
                ksi_2000[gi] = int(w_ksi[idx_arr].sum())

                dx = acc_xy[idx_arr, 0] - sub_xy[offset, 0]
                dy = acc_xy[idx_arr, 1] - sub_xy[offset, 1]
                d2 = dx * dx + dy * dy

                m1000 = d2 <= 1_000_000.0
                if np.any(m1000):
                    i1000 = idx_arr[m1000]
                    col_1000[gi] = len(i1000)
                    ksi_1000[gi] = int(w_ksi[i1000].sum())
                    multi_1000[gi] = int(w_multi[i1000].sum())
                    jct_1000[gi] = int(w_jct[i1000].sum())
                    dark_1000[gi] = int(w_dark[i1000].sum())
                    wet_1000[gi] = int(w_wet[i1000].sum())
                    ped_1000[gi] = int(w_ped[i1000].sum())
                    cyc_1000[gi] = int(w_cyc[i1000].sum())
                    vru_1000[gi] = int(w_vru[i1000].sum())

                    m500 = d2[m1000] <= 250_000.0
                    if np.any(m500):
                        i500 = i1000[m500]
                        col_500[gi] = len(i500)
                        ksi_500[gi] = int(w_ksi[i500].sum())
                        ped_500[gi] = int(w_ped[i500].sum())

    ksi_rate_1000 = np.where(col_1000 > 0, ksi_1000 / np.maximum(col_1000, 1), np.nan)

    def _ni32(arr: np.ndarray) -> pl.Series:
        return pl.Series(arr).replace(-1, None).cast(pl.Int32)

    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            "s19_collisions_500m": _ni32(col_500),
            "s19_collisions_1000m": _ni32(col_1000),
            "s19_collisions_2000m": _ni32(col_2000),
            "s19_ksi_500m": _ni32(ksi_500),
            "s19_ksi_1000m": _ni32(ksi_1000),
            "s19_ksi_2000m": _ni32(ksi_2000),
            "s19_ksi_rate_1000m": np.round(ksi_rate_1000, 3),
            "s19_multi_vehicle_1000m": _ni32(multi_1000),
            "s19_junction_collisions_1000m": _ni32(jct_1000),
            "s19_dark_collisions_1000m": _ni32(dark_1000),
            "s19_wet_icy_collisions_1000m": _ni32(wet_1000),
            "s19_pedestrian_casualties_500m": _ni32(ped_500),
            "s19_pedestrian_casualties_1000m": _ni32(ped_1000),
            "s19_cyclist_casualties_1000m": _ni32(cyc_1000),
            "s19_vru_casualties_1000m": _ni32(vru_1000),
            "s19_dist_nearest_collision_m": np.round(dist_nearest, 1),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    silver_path = cfg.silver_dir / "stats19.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver STATS19 features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features)"
    )
    return silver_path


def run_stats19(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    paths = download_stats19(cfg, manifest, force=force)
    return build_stats19_silver(cfg, paths)
