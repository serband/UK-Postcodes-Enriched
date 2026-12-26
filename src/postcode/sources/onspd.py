"""ONS Postcode Directory (ONSPD) auto-discovery, download, and Silver spine builder."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import duckdb
import httpx
import numpy as np
import polars as pl
from pyproj import Transformer
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

ARCGIS_SEARCH_URL = "https://www.arcgis.com/sharing/rest/search"
ARCGIS_ITEM_DATA_URL = "https://www.arcgis.com/sharing/rest/content/items/{item_id}/data"

console = Console()


@dataclass(frozen=True)
class OnspdRelease:
    item_id: str
    title: str
    modified_ms: int
    download_url: str


def discover_latest_onspd() -> OnspdRelease:
    """Query the official ONS ArcGIS Online catalog for the latest ONSPD CSV Collection."""
    params = {
        "q": 'title:"ONS Postcode Directory" AND type:"CSV Collection" AND owner:ONSGeography_data',
        "sortField": "modified",
        "sortOrder": "desc",
        "num": 15,
        "f": "json",
    }
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(ARCGIS_SEARCH_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()

    for item in payload.get("results", []):
        title = item.get("title", "")
        if "user guide" in title.lower():
            continue
        item_id = item["id"]
        return OnspdRelease(
            item_id=item_id,
            title=title,
            modified_ms=int(item.get("modified", 0)),
            download_url=ARCGIS_ITEM_DATA_URL.format(item_id=item_id),
        )

    raise RuntimeError("Could not find an official ONSPD CSV Collection release via ONS ArcGIS API.")


def download_onspd(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> tuple[Path, OnspdRelease]:
    """Download the latest ONSPD ZIP to bronze if newer than what is recorded in the manifest."""
    cfg.ensure_dirs()
    release = discover_latest_onspd()
    bronze_dir = cfg.bronze_dir / "onspd"
    bronze_dir.mkdir(parents=True, exist_ok=True)

    safe_slug = re.sub(r"[^A-Za-z0-9]+", "_", release.title).strip("_")
    zip_path = bronze_dir / f"{safe_slug}.zip"

    if not force and manifest.is_up_to_date("onspd", release.item_id, zip_path):
        console.print(f"[green]ONSPD already up to date:[/green] {release.title} ({zip_path.name})")
        return zip_path, release

    console.print(f"[cyan]Downloading latest ONSPD:[/cyan] {release.title}")
    tmp_path = zip_path.with_suffix(".zip.part")

    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        with client.stream("GET", release.download_url) as resp:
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
        "onspd",
        version_id=release.item_id,
        metadata={
            "title": release.title,
            "modified_ms": release.modified_ms,
            "download_url": release.download_url,
            "file": str(zip_path.relative_to(cfg.bronze_dir)),
            "size_bytes": zip_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved ONSPD archive:[/green] {zip_path}")
    return zip_path, release


def _extract_area_code(prefix: str) -> str:
    match = re.match(r"^([A-Z]{1,2})", prefix.strip().upper())
    if not match:
        raise ValueError(f"Invalid UK postcode prefix: {prefix!r}")
    return match.group(1)


def _select_csv_member(zf: zipfile.ZipFile, postcode_prefix: str | None) -> str:
    """Pick the area multi_csv if scoped to a prefix (fast), otherwise the full UK CSV."""
    names = zf.namelist()
    if postcode_prefix:
        area = _extract_area_code(postcode_prefix)
        pattern = re.compile(rf"(^|/)Data/multi_csv/.*_UK_{area}\.csv$", re.IGNORECASE)
        for name in names:
            if pattern.search(name):
                return name

    # Fallback: main full UK CSV under Data/
    main_candidates = [
        n for n in names if re.search(r"(^|/)Data/ONSPD_.*_UK\.csv$", n, re.IGNORECASE)
    ]
    if main_candidates:
        return main_candidates[0]

    # Last resort: largest CSV in archive
    csv_files = [info for info in zf.infolist() if info.filename.lower().endswith(".csv")]
    if not csv_files:
        raise RuntimeError("No CSV files found inside ONSPD ZIP archive.")
    return max(csv_files, key=lambda i: i.file_size).filename


def _pick_col(header: set[str], candidates: list[str], regex: str | None = None) -> str | None:
    for c in candidates:
        if c in header:
            return c
    if regex:
        matches = sorted(c for c in header if re.fullmatch(regex, c))
        if matches:
            return matches[-1]  # Prefer the most recent year suffix (e.g. lad26cd over lad24cd)
    return None


def build_onspd_silver(cfg: PipelineConfig, zip_path: Path) -> Path:
    """Extract and transform ONSPD into a clean, typed Silver Parquet spine."""
    cfg.ensure_dirs()
    extract_dir = cfg.bronze_dir / "onspd" / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        member = _select_csv_member(zf, cfg.postcode_prefix)
        console.print(f"[cyan]Extracting[/cyan] {member} from {zip_path.name}...")
        extracted_csv = Path(zf.extract(member, path=extract_dir))

    # Inspect CSV header to handle ONS column naming & year-suffix changes across quarterly releases
    with extracted_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        raw_cols = [c.strip() for c in next(reader)]
    header = set(raw_cols)

    col_pcds = _pick_col(header, ["pcds", "pcd8", "pcd7", "pcd2", "pcd"])
    col_dointr = _pick_col(header, ["dointr"])
    col_doterm = _pick_col(header, ["doterm"])
    col_usertype = _pick_col(header, ["usrtypind", "usertype"])
    col_east = _pick_col(header, ["east1m", "oseast1m"])
    col_north = _pick_col(header, ["north1m", "osnrth1m"])
    col_grdind = _pick_col(header, ["gridind", "osgrdind"])
    col_lat = _pick_col(header, ["lat"])
    col_lon = _pick_col(header, ["long", "lon"])
    col_ctry = _pick_col(header, ["ctry"], regex=r"ctry\d{2}cd")
    col_rgn = _pick_col(header, ["rgn"], regex=r"rgn\d{2}cd")
    col_laua = _pick_col(header, ["oslaua"], regex=r"lad\d{2}cd")
    col_oa = _pick_col(header, ["oa21cd", "oa21"], regex=r"oa\d{2}cd")
    col_lsoa = _pick_col(header, ["lsoa21cd", "lsoa21"], regex=r"lsoa\d{2}cd")
    col_msoa = _pick_col(header, ["msoa21cd", "msoa21"], regex=r"msoa\d{2}cd")
    col_ru = _pick_col(header, ["ruc21ind", "ru21ind", "ruc11ind", "ru11ind"], regex=r"ruc?\d{2}ind")
    col_oac = _pick_col(header, ["oac21ind", "oac11ind"], regex=r"oac\d{2}ind")
    col_imd = _pick_col(header, ["imd25ind", "imd20ind", "imd"], regex=r"imd\d{2}ind")
    col_pfa = _pick_col(header, ["pfa"], regex=r"pfa\d{2}cd")

    if not col_pcds or not col_east or not col_north:
        raise RuntimeError(f"Unexpected ONSPD CSV schema. Columns found: {sorted(header)[:25]}")

    def opt_str(col: str | None) -> str:
        return f'NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\')' if col else "NULL::VARCHAR"

    def opt_int(col: str | None) -> str:
        return f'TRY_CAST(NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\') AS INTEGER)' if col else "NULL::INTEGER"

    def opt_double(col: str | None) -> str:
        return f'TRY_CAST(NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\') AS DOUBLE)' if col else "NULL::DOUBLE"

    where_clauses: list[str] = []
    if cfg.active_only and col_doterm:
        where_clauses.append(f'NULLIF(TRIM(CAST("{col_doterm}" AS VARCHAR)), \'\') IS NULL')
    if cfg.require_coordinates:
        where_clauses.append(
            f'TRY_CAST(NULLIF(TRIM(CAST("{col_east}" AS VARCHAR)), \'\') AS DOUBLE) IS NOT NULL '
            f'AND TRY_CAST(NULLIF(TRIM(CAST("{col_north}" AS VARCHAR)), \'\') AS DOUBLE) IS NOT NULL'
        )
        if col_grdind:
            # Exclude grid quality 9 (no coordinates)
            where_clauses.append(f'TRY_CAST("{col_grdind}" AS INTEGER) BETWEEN 1 AND 8')
    if cfg.postcode_prefix:
        # Match either exact outward code (e.g. "SW1A ") or area prefix (e.g. "SW")
        prefix = cfg.postcode_prefix.upper()
        if re.search(r"\d", prefix):
            # District-level prefix like "SW1A" -> must match outward code exactly ("SW1A %")
            where_clauses.append(f"UPPER(TRIM(CAST(\"{col_pcds}\" AS VARCHAR))) LIKE '{prefix} %'")
        else:
            # Area-level prefix like "SW" -> matches SW followed by digit
            where_clauses.append(f"REGEXP_MATCHES(UPPER(TRIM(CAST(\"{col_pcds}\" AS VARCHAR))), '^{prefix}[0-9]')")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    silver_path = cfg.silver_dir / "onspd.parquet"
    query = f"""
    COPY (
        WITH base AS (
            SELECT
                UPPER(REGEXP_REPLACE(TRIM(CAST("{col_pcds}" AS VARCHAR)), '\\s+', ' ')) AS postcode,
                {opt_str(col_dointr)} AS introduced_ym,
                {opt_str(col_doterm)} AS terminated_ym,
                {opt_int(col_usertype)} AS user_type,
                {opt_double(col_east)} AS easting,
                {opt_double(col_north)} AS northing,
                {opt_int(col_grdind)} AS grid_quality,
                {opt_double(col_lat)} AS lat,
                {opt_double(col_lon)} AS lon,
                {opt_str(col_ctry)} AS country_code,
                {opt_str(col_rgn)} AS region_code,
                {opt_str(col_laua)} AS local_authority_code,
                {opt_str(col_oa)} AS oa21_code,
                {opt_str(col_lsoa)} AS lsoa21_code,
                {opt_str(col_msoa)} AS msoa21_code,
                {opt_str(col_ru)} AS urban_rural_code,
            {opt_str(col_oac)} AS oac21_code,
            CASE WHEN {opt_int(col_imd)} > 0 THEN {opt_int(col_imd)} ELSE NULL END AS imd_rank,
            {opt_str(col_pfa)} AS police_force_code
        FROM read_csv_auto('{extracted_csv.as_posix()}', all_varchar=true, header=true)
        {where_sql}
    )
    SELECT
        postcode,
        REGEXP_EXTRACT(postcode, '^([A-Z]+)', 1) AS postcode_area,
        SPLIT_PART(postcode, ' ', 1) AS postcode_district,
        SPLIT_PART(postcode, ' ', 1) || ' ' || LEFT(SPLIT_PART(postcode, ' ', 2), 1) AS postcode_sector,
        (user_type = 1) AS is_large_user,
        introduced_ym,
        easting,
        northing,
        grid_quality,
        lat,
        lon,
        country_code,
        region_code,
        local_authority_code,
        oa21_code,
        lsoa21_code,
        msoa21_code,
        urban_rural_code,
        oac21_code,
        imd_rank,
        CASE
            WHEN imd_rank IS NOT NULL THEN ROUND(
                (imd_rank - 1.0) / NULLIF(MAX(imd_rank) OVER (PARTITION BY country_code) - 1.0, 0.0),
                4
            )
            ELSE NULL
        END AS imd_pct_rank,
        police_force_code
    FROM base
    ORDER BY postcode
    ) TO '{silver_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    con = duckdb.connect()
    try:
        df = pl.from_arrow(con.sql(query.split("COPY (")[1].rsplit(") TO ", 1)[0]).to_arrow_table())
    finally:
        con.close()

    # ONSPD stores Irish Grid (EPSG:29903) coordinates in easting/northing for Northern Ireland,
    # which numerically collide with British National Grid over Wirral/Cheshire.
    # Reproject NI (lon, lat) from WGS84 into EPSG:27700 so spatial math is UK-consistent.
    ni_mask = (
        (pl.col("country_code") == "N92000002")
        & pl.col("lon").is_not_null()
        & pl.col("lat").is_not_null()
    )
    ni_indices = np.flatnonzero(df.select(ni_mask.fill_null(False)).to_series().to_numpy())
    if len(ni_indices) > 0:
        tx = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
        e_arr = df["easting"].to_numpy().astype(np.float64).copy()
        n_arr = df["northing"].to_numpy().astype(np.float64).copy()
        ni_lon = df["lon"].to_numpy().astype(np.float64)[ni_indices]
        ni_lat = df["lat"].to_numpy().astype(np.float64)[ni_indices]
        ni_e, ni_n = tx.transform(ni_lon, ni_lat)
        e_arr[ni_indices] = np.round(ni_e, 1)
        n_arr[ni_indices] = np.round(ni_n, 1)
        df = df.with_columns(
            pl.Series("easting", e_arr),
            pl.Series("northing", n_arr),
        )
        console.print(f"[cyan]Reprojected {len(ni_indices):,} Northern Ireland postcodes from WGS84 to EPSG:27700[/cyan]")

    df.write_parquet(silver_path, compression="zstd")
    row_count = df.height

    console.print(
        f"[green]Built Silver ONSPD spine:[/green] {silver_path} ([bold]{row_count:,}[/bold] postcodes)"
    )
    return silver_path


def run_onspd(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    zip_path, _ = download_onspd(cfg, manifest, force=force)
    return build_onspd_silver(cfg, zip_path)
