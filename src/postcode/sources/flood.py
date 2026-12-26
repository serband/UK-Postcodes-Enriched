"""Environment Agency Flood Risk fetcher and Silver feature builder (England)."""

from __future__ import annotations

import sqlite3
import zipfile
from pathlib import Path

import duckdb
import httpx
import numpy as np
import polars as pl
import shapely
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from shapely.strtree import STRtree

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

ENGLAND_COUNTRY_CODE = "E92000001"
EA_API_BASE = "https://environment.data.gov.uk/api/datasets"

EA_DATASETS: dict[str, tuple[str, str]] = {
    "postcodes_risk": ("fb921496-1788-4fc2-b469-7b51e2a45553", "Postcodes_Risk_Assessment_All.csv"),
    "rofrs_postcodes": ("97781741-2982-4802-af2e-313fe3fd8f7e", "RoFRS_Postcodes_in_Areas_at_Risk.zip"),
    "warning_areas": ("f22bbda9-3d62-47ec-868f-1842ef1f7692", "Flood_Warning_Areas.gpkg.zip"),
    "alert_areas": ("f40b4412-5e35-4fec-935b-b2b6707e4b92", "Flood_Alert_Areas.gpkg.zip"),
    "recorded_outlines": ("ed73f2e8-a3c2-44db-952d-6e359c7c3987", "Recorded_Flood_Outlines.gpkg.zip"),
}

console = Console()


def _ea_url(dataset_id: str, filename: str) -> str:
    return f"{EA_API_BASE}/{dataset_id}/files/{filename}/download"


def download_flood(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> dict[str, Path]:
    """Download the 5 Environment Agency open flood datasets if any upstream version changed."""
    cfg.ensure_dirs()
    flood_dir = cfg.bronze_dir / "flood"
    flood_dir.mkdir(parents=True, exist_ok=True)
    local_paths = {key: flood_dir / fname for key, (_, fname) in EA_DATASETS.items()}

    version_parts: list[str] = []
    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for key, (ds_id, fname) in EA_DATASETS.items():
            url = _ea_url(ds_id, fname)
            try:
                with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as r:
                    cr = r.headers.get("content-range", "")
                    total_part = cr.split("/")[-1] if "/" in cr else r.headers.get("content-length", "")
                    etag = (r.headers.get("etag") or "").strip('"')
                    lm = r.headers.get("last-modified", "")
                    version_parts.append(f"{key}:{total_part}:{etag or lm}")
            except Exception as exc:
                console.print(f"[yellow]EA probe failed for {fname} ({exc})[/yellow]")
                version_parts.append(f"{key}:unknown")

        version_id = "|".join(version_parts)
        all_exist = all(p.exists() and p.stat().st_size > 0 for p in local_paths.values())

        if not force and all_exist and manifest.is_up_to_date("ea_flood", version_id, local_paths["postcodes_risk"]):
            console.print("[green]EA Flood Risk datasets already up to date[/green]")
            return local_paths

        for key, (ds_id, fname) in EA_DATASETS.items():
            target = local_paths[key]
            url = _ea_url(ds_id, fname)
            if not force and target.exists() and target.stat().st_size > 0:
                existing = manifest.get("ea_flood")
                if existing and f"{key}:" in str(existing.get("version_id", "")):
                    old_part = next(
                        (p for p in str(existing.get("version_id", "")).split("|") if p.startswith(f"{key}:")),
                        None,
                    )
                    new_part = next((p for p in version_parts if p.startswith(f"{key}:")), None)
                    if old_part and old_part == new_part:
                        console.print(f"[green]Cached EA file up to date:[/green] {fname}")
                        continue

            console.print(f"[cyan]Downloading EA Flood dataset:[/cyan] {fname}...")
            tmp = target.with_suffix(target.suffix + ".part")
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    with (
                        tmp.open("wb") as f,
                        Progress(
                            TextColumn("[bold blue]{task.description}"),
                            BarColumn(),
                            DownloadColumn(),
                            TransferSpeedColumn(),
                            console=console,
                        ) as progress,
                    ):
                        task = progress.add_task(fname, total=total or None)
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            f.write(chunk)
                            progress.update(task, advance=len(chunk))
                tmp.replace(target)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

    total_bytes = sum(p.stat().st_size for p in local_paths.values())
    manifest.record(
        "ea_flood",
        version_id=version_id,
        metadata={
            "title": "Environment Agency Flood Risk (England — Postcodes, RoFRS, Warning/Alert Areas, Recorded Outlines)",
            "files": [fname for _, fname in EA_DATASETS.values()],
            "size_bytes": total_bytes,
        },
    )
    console.print(f"[green]Saved EA Flood datasets:[/green] {total_bytes / 1_048_576:.1f} MB")
    return local_paths


def _extract_member(zip_path: Path, suffix: str, out_dir: Path, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [n for n in zf.namelist() if n.lower().endswith(suffix.lower())]
        if not matches:
            raise RuntimeError(f"No file ending in '{suffix}' found in {zip_path.name}: {zf.namelist()}")
        member = matches[0]
        target = out_dir / Path(member).name
        if force or not target.exists() or target.stat().st_size == 0:
            with zf.open(member) as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
        return target


def _strip_gpkg_header(blob: bytes) -> bytes:
    """Strip the GeoPackage binary header (GP magic, version, flags, srs_id, optional envelope) to raw WKB."""
    if len(blob) < 8 or blob[:2] != b"GP":
        return blob
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(env_ind, 0)
    return blob[8 + env_len :]


def _load_gpkg_geoms(gpkg_path: Path) -> np.ndarray:
    """Read polygon geometries directly from a GeoPackage SQLite table (handles stray curved geometries)."""
    con = sqlite3.connect(f"file:{gpkg_path.as_posix()}?mode=ro", uri=True)
    try:
        tbl, geom_col = con.execute(
            "SELECT table_name, column_name FROM gpkg_geometry_columns LIMIT 1"
        ).fetchone()
        qtbl = '"' + str(tbl).replace('"', '""') + '"'
        qcol = '"' + str(geom_col).replace('"', '""') + '"'
        raw_wkbs = [
            _strip_gpkg_header(blob)
            for (blob,) in con.execute(f"SELECT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL")
            if blob is not None
        ]
    finally:
        con.close()

    if not raw_wkbs:
        return np.array([], dtype=object)

    try:
        geoms = shapely.from_wkb(raw_wkbs)
    except Exception:
        parsed = []
        skipped = 0
        for wkb in raw_wkbs:
            try:
                g = shapely.from_wkb(wkb)
                if g is not None and not g.is_empty:
                    parsed.append(g)
            except Exception:
                skipped += 1
        if skipped:
            console.print(f"[yellow]Skipped {skipped} unsupported curve/invalid geometry(ies) in {gpkg_path.name}[/yellow]")
        if not parsed:
            return np.array([], dtype=object)
        geoms = np.asarray(parsed, dtype=object)

    # Sanity-check BNG bounds on a sample
    b = shapely.total_bounds(geoms[: min(len(geoms), 500)])
    if len(b) == 4 and (b[0] < -1000 or b[2] > 750_000 or b[1] < -1000 or b[3] > 1_350_000):
        raise RuntimeError(f"Unexpected non-BNG coordinates in {gpkg_path.name}: total_bounds={b}")
    return geoms


def _resolve_input(path: Path, suffix: str, extract_dir: Path) -> Path:
    if path.suffix.lower() == ".zip":
        return _extract_member(path, suffix, extract_dir)
    return path


def build_flood_silver(cfg: PipelineConfig, files: dict[str, Path]) -> Path:
    """Combine EA postcode flood risk tables and GeoPackage polygon overlays into Silver."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    extract_dir = cfg.bronze_dir / "flood" / "extracted"
    pc_risk_csv = _resolve_input(files["postcodes_risk"], ".csv", extract_dir)
    rofrs_csv = _resolve_input(files["rofrs_postcodes"], ".csv", extract_dir)
    warn_gpkg = _resolve_input(files["warning_areas"], ".gpkg", extract_dir)
    alert_gpkg = _resolve_input(files["alert_areas"], ".gpkg", extract_dir)
    hist_gpkg = _resolve_input(files["recorded_outlines"], ".gpkg", extract_dir)

    schema_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in schema_cols
    is_eng_sql = f"s.country_code = '{ENGLAND_COUNTRY_CODE}'" if has_country else "TRUE"
    country_select = "country_code," if has_country else f"'{ENGLAND_COUNTRY_CODE}' AS country_code,"

    # 1. Tabular postcode joins via DuckDB
    con = duckdb.connect()
    try:
        norm_pc = "UPPER(REGEXP_REPLACE(TRIM(CAST({col} AS VARCHAR)), '\\s+', ' '))"
        tab_df = pl.from_arrow(
            con.sql(
                f"""
                WITH spine AS (
                    SELECT
                        postcode,
                        {country_select}
                        easting,
                        northing
                    FROM read_parquet('{onspd_path.as_posix()}')
                ),
                lt AS (
                    SELECT
                        {norm_pc.format(col='"Postcode"')} AS postcode,
                        COALESCE(TRY_CAST("HIGH_CNT" AS INTEGER), 0) AS high_cnt,
                        COALESCE(TRY_CAST("MED_CNT" AS INTEGER), 0) AS med_cnt,
                        COALESCE(TRY_CAST("LOW_CNT" AS INTEGER), 0) AS low_cnt,
                        LOWER(TRIM(COALESCE(CAST("GWTR_RISK" AS VARCHAR), ''))) AS gwtr_raw
                    FROM read_csv_auto('{pc_risk_csv.as_posix()}', header=true, all_varchar=true)
                    WHERE "Postcode" IS NOT NULL
                    QUALIFY ROW_NUMBER() OVER (PARTITION BY {norm_pc.format(col='"Postcode"')} ORDER BY TRY_CAST("HIGH_CNT" AS INTEGER) DESC) = 1
                ),
                rofrs AS (
                    SELECT
                        {norm_pc.format(col='"PC"')} AS postcode,
                        COALESCE(TRY_CAST("TOT_CNT_High" AS INTEGER), 0) AS r_high,
                        COALESCE(TRY_CAST("TOT_CNT_Medium" AS INTEGER), 0) AS r_med,
                        COALESCE(TRY_CAST("TOT_CNT_Low" AS INTEGER), 0) AS r_low,
                        TRY_CAST("cntpc" AS DOUBLE) AS cntpc
                    FROM read_csv_auto('{rofrs_csv.as_posix()}', header=true, all_varchar=true)
                    WHERE "PC" IS NOT NULL AND CAST("PC" AS VARCHAR) NOT LIKE '%*%'
                    QUALIFY ROW_NUMBER() OVER (PARTITION BY {norm_pc.format(col='"PC"')} ORDER BY TRY_CAST("cntpc" AS DOUBLE) DESC) = 1
                )
                SELECT
                    s.postcode,
                    s.country_code,
                    s.easting,
                    s.northing,
                    CASE WHEN {is_eng_sql} AND lt.postcode IS NOT NULL THEN lt.high_cnt ELSE NULL END AS flood_lt_high_props,
                    CASE WHEN {is_eng_sql} AND lt.postcode IS NOT NULL THEN lt.med_cnt ELSE NULL END AS flood_lt_med_props,
                    CASE WHEN {is_eng_sql} AND lt.postcode IS NOT NULL THEN lt.low_cnt ELSE NULL END AS flood_lt_low_props,
                    CASE
                        WHEN {is_eng_sql} AND lt.postcode IS NOT NULL THEN (lt.high_cnt + lt.med_cnt + lt.low_cnt) > 0
                        ELSE NULL
                    END AS flood_lt_any_risk,
                    CASE
                        WHEN NOT ({is_eng_sql}) OR lt.postcode IS NULL THEN NULL
                        WHEN lt.high_cnt > 0 THEN 'high'
                        WHEN lt.med_cnt > 0 THEN 'medium'
                        WHEN lt.low_cnt > 0 THEN 'low'
                        ELSE 'none'
                    END AS flood_lt_risk_band,
                    CASE
                        WHEN NOT ({is_eng_sql}) OR lt.postcode IS NULL THEN NULL
                        WHEN lt.gwtr_raw IN ('possible', 'likely', 'yes', 'true') THEN TRUE
                        WHEN lt.gwtr_raw IN ('unlikely', 'no', 'false', 'none') THEN FALSE
                        ELSE NULL
                    END AS flood_gwtr_possible,
                    CASE WHEN {is_eng_sql} THEN COALESCE(rofrs.r_high, 0) ELSE NULL END AS flood_rofrs_high_props,
                    CASE WHEN {is_eng_sql} THEN COALESCE(rofrs.r_med, 0) ELSE NULL END AS flood_rofrs_med_props,
                    CASE WHEN {is_eng_sql} THEN COALESCE(rofrs.r_low, 0) ELSE NULL END AS flood_rofrs_low_props,
                    CASE
                        WHEN NOT ({is_eng_sql}) THEN NULL
                        WHEN rofrs.postcode IS NULL THEN 0.0
                        ELSE ROUND(
                            LEAST(1.0, GREATEST(0.0, (rofrs.r_high + rofrs.r_med + rofrs.r_low) / NULLIF(rofrs.cntpc, 0.0))),
                            4
                        )
                    END AS flood_rofrs_pct_at_risk
                FROM spine s
                LEFT JOIN lt ON s.postcode = lt.postcode
                LEFT JOIN rofrs ON s.postcode = rofrs.postcode
                ORDER BY s.postcode
                """
            ).to_arrow_table()
        )
    finally:
        con.close()

    n_pc = tab_df.height
    is_eng = (tab_df["country_code"] == ENGLAND_COUNTRY_CODE).fill_null(False).to_numpy()
    eng_indices = np.flatnonzero(is_eng)
    eng_e = tab_df["easting"].to_numpy().astype(np.float64)[eng_indices]
    eng_n = tab_df["northing"].to_numpy().astype(np.float64)[eng_indices]

    # Log England match rate for Postcodes_Risk_Assessment_All.csv
    if len(eng_indices) > 0:
        eng_lt_matched = int(tab_df.filter(pl.col("country_code") == ENGLAND_COUNTRY_CODE)["flood_lt_high_props"].is_not_null().sum())
        console.print(
            f"[cyan]EA long-term postcode risk matched {eng_lt_matched:,} / {len(eng_indices):,} England postcodes "
            f"({100.0 * eng_lt_matched / len(eng_indices):.1f}%)[/cyan]"
        )

    # 2. Polygon spatial joins via Shapely STRtree (England only)
    in_warn: list[bool | None] = [None] * n_pc
    in_alert: list[bool | None] = [None] * n_pc
    hist_cnt = np.full(n_pc, -1, dtype=np.int32)
    hist_250m: list[bool | None] = [None] * n_pc

    if len(eng_indices) > 0:
        warn_arr = np.zeros(len(eng_indices), dtype=bool)
        alert_arr = np.zeros(len(eng_indices), dtype=bool)
        hcnt_arr = np.zeros(len(eng_indices), dtype=np.int32)
        h250_arr = np.zeros(len(eng_indices), dtype=bool)

        chunk_size = 100_000

        # Warning Areas
        warn_geoms = _load_gpkg_geoms(warn_gpkg)
        console.print(f"[cyan]Spatial join: {len(warn_geoms):,} Flood Warning Areas...[/cyan]")
        if len(warn_geoms) > 0:
            warn_tree = STRtree(warn_geoms)
            for start in range(0, len(eng_indices), chunk_size):
                end = min(start + chunk_size, len(eng_indices))
                pts = shapely.points(eng_e[start:end], eng_n[start:end])
                pt_idx, _ = warn_tree.query(pts, predicate="intersects")
                if len(pt_idx) > 0:
                    warn_arr[start + np.unique(pt_idx)] = True

        # Alert Areas
        alert_geoms = _load_gpkg_geoms(alert_gpkg)
        console.print(f"[cyan]Spatial join: {len(alert_geoms):,} Flood Alert Areas...[/cyan]")
        if len(alert_geoms) > 0:
            alert_tree = STRtree(alert_geoms)
            for start in range(0, len(eng_indices), chunk_size):
                end = min(start + chunk_size, len(eng_indices))
                pts = shapely.points(eng_e[start:end], eng_n[start:end])
                pt_idx, _ = alert_tree.query(pts, predicate="intersects")
                if len(pt_idx) > 0:
                    alert_arr[start + np.unique(pt_idx)] = True

        # Recorded Flood Outlines
        hist_geoms = _load_gpkg_geoms(hist_gpkg)
        console.print(f"[cyan]Spatial join: {len(hist_geoms):,} Recorded Flood Outlines...[/cyan]")
        if len(hist_geoms) > 0:
            hist_tree = STRtree(hist_geoms)
            for start in range(0, len(eng_indices), chunk_size):
                end = min(start + chunk_size, len(eng_indices))
                pts = shapely.points(eng_e[start:end], eng_n[start:end])
                pt_idx, _ = hist_tree.query(pts, predicate="intersects")
                if len(pt_idx) > 0:
                    counts = np.bincount(pt_idx, minlength=end - start)
                    hcnt_arr[start:end] = counts
                pt_idx_250, _ = hist_tree.query(pts, predicate="dwithin", distance=250.0)
                if len(pt_idx_250) > 0:
                    h250_arr[start + np.unique(pt_idx_250)] = True

        for pos, gi in enumerate(eng_indices):
            in_warn[gi] = bool(warn_arr[pos])
            in_alert[gi] = bool(alert_arr[pos])
            hist_cnt[gi] = int(hcnt_arr[pos])
            hist_250m[gi] = bool(h250_arr[pos])

    out_df = tab_df.select(
        [
            "postcode",
            pl.col("flood_lt_high_props").cast(pl.Int32),
            pl.col("flood_lt_med_props").cast(pl.Int32),
            pl.col("flood_lt_low_props").cast(pl.Int32),
            pl.col("flood_lt_any_risk").cast(pl.Boolean),
            pl.col("flood_lt_risk_band").cast(pl.String),
            pl.col("flood_gwtr_possible").cast(pl.Boolean),
            pl.col("flood_rofrs_high_props").cast(pl.Int32),
            pl.col("flood_rofrs_med_props").cast(pl.Int32),
            pl.col("flood_rofrs_low_props").cast(pl.Int32),
            pl.col("flood_rofrs_pct_at_risk").cast(pl.Float64),
        ]
    ).with_columns(
        [
            pl.Series("flood_in_warning_area", in_warn, dtype=pl.Boolean),
            pl.Series("flood_in_alert_area", in_alert, dtype=pl.Boolean),
            pl.Series("flood_historic_events_count", hist_cnt).replace(-1, None).cast(pl.Int32),
            pl.Series("flood_historic_within_250m", hist_250m, dtype=pl.Boolean),
        ]
    )

    silver_path = cfg.silver_dir / "flood.parquet"
    out_df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver EA Flood features:[/green] {silver_path} "
        f"([bold]{out_df.height:,}[/bold] postcodes × [bold]{out_df.width - 1}[/bold] features)"
    )
    return silver_path


def run_flood(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    files = download_flood(cfg, manifest, force=force)
    return build_flood_silver(cfg, files)
