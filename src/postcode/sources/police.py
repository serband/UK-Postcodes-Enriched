"""data.police.uk Vehicle Crime & Burglary — pilot polygon API + full-UK bulk archive & cKDTree."""

from __future__ import annotations

import csv
import io
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from pyproj import Transformer
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from scipy.spatial import cKDTree

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

POLICE_DATES_URL = "https://data.police.uk/api/crimes-street-dates"
POLICE_CRIME_URL = "https://data.police.uk/api/crimes-street/{category}"
POLICE_ARCHIVE_URL = "https://data.police.uk/data/archive/{latest_month}.zip"

console = Console()


def discover_police_months(n_months: int = 24) -> list[str]:
    """Query data.police.uk API for the latest N available YYYY-MM months (newest first)."""
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(POLICE_DATES_URL)
        resp.raise_for_status()
        dates = [item["date"] for item in resp.json()]
    return dates[:n_months]


def _fetch_crimes_bbox_api(
    client: httpx.Client,
    category: str,
    ym: str,
    bbox_wgs84: tuple[float, float, float, float],
) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    poly = f"{min_lat:.5f},{min_lon:.5f}:{min_lat:.5f},{max_lon:.5f}:{max_lat:.5f},{max_lon:.5f}:{max_lat:.5f},{min_lon:.5f}"

    for attempt in range(4):
        resp = client.post(POLICE_CRIME_URL.format(category=category), data={"date": ym, "poly": poly})
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
    return []


def _download_police_bulk_archive(
    cfg: PipelineConfig,
    manifest: Manifest,
    months: list[str],
    force: bool = False,
) -> Path:
    """Download the official UK rolling 36-month archive ZIP and stream-filter to 24m vehicle-crime & burglary."""
    p_dir = cfg.bronze_dir / "police"
    p_dir.mkdir(parents=True, exist_ok=True)

    latest_month = months[0]
    bronze_parquet = p_dir / "police_uk.parquet"
    zip_path = p_dir / f"archive_{latest_month}.zip"
    version_key = f"archive:{latest_month}"

    if not force and manifest.is_up_to_date("police_crime", version_key, bronze_parquet):
        console.print(f"[green]Police UK archive already up to date:[/green] through {latest_month}")
        return bronze_parquet

    url = POLICE_ARCHIVE_URL.format(latest_month=latest_month)
    if force or not zip_path.exists():
        console.print(f"[cyan]Downloading data.police.uk UK archive ({latest_month}, ~1.7 GB)...[/cyan]")
        tmp_path = zip_path.with_suffix(".zip.part")
        with httpx.Client(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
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
                    task = progress.add_task(zip_path.name, total=total or None)
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))
        tmp_path.replace(zip_path)

    target_months = set(months)
    console.print(f"[cyan]Streaming {len(target_months)} months of vehicle-crime & burglary from {zip_path.name}...[/cyan]")
    cats: list[str] = []
    mths: list[str] = []
    lats: list[float] = []
    lons: list[float] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        street_csvs = [
            name
            for name in zf.namelist()
            if name.endswith("-street.csv") and name.split("/")[0] in target_months
        ]
        for name in street_csvs:
            with zf.open(name) as raw_f:
                reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig", errors="ignore"))
                for row in reader:
                    ctype = row.get("Crime type", "")
                    if ctype == "Vehicle crime":
                        cat = "vehicle-crime"
                    elif ctype == "Burglary":
                        cat = "burglary"
                    else:
                        continue
                    lat_s = row.get("Latitude", "")
                    lon_s = row.get("Longitude", "")
                    if not lat_s or not lon_s:
                        continue
                    try:
                        lat_v = float(lat_s)
                        lon_v = float(lon_s)
                    except ValueError:
                        continue
                    cats.append(cat)
                    mths.append(row.get("Month", name.split("/")[0]))
                    lats.append(lat_v)
                    lons.append(lon_v)

    df = pl.DataFrame({"category": cats, "month": mths, "lat": lats, "lon": lons})
    df.write_parquet(bronze_parquet, compression="zstd")

    manifest.record(
        "police_crime",
        version_id=version_key,
        metadata={
            "title": f"data.police.uk UK Archive ({months[-1]} to {latest_month})",
            "latest_month": latest_month,
            "months_count": len(months),
            "record_count": df.height,
            "file": str(bronze_parquet.relative_to(cfg.bronze_dir)),
            "size_bytes": bronze_parquet.stat().st_size,
        },
    )
    console.print(f"[green]Extracted UK police crime records:[/green] {bronze_parquet} ([bold]{df.height:,}[/bold] incidents)")
    return bronze_parquet


def download_police_crimes(
    cfg: PipelineConfig,
    manifest: Manifest,
    bbox_wgs84: tuple[float, float, float, float],
    use_bulk_archive: bool = False,
    force: bool = False,
) -> tuple[Path, list[str]]:
    """Download 24 months of vehicle-crime & burglary via bulk archive (full UK) or polygon API (pilot)."""
    cfg.ensure_dirs()
    months = discover_police_months(24)

    if use_bulk_archive:
        return _download_police_bulk_archive(cfg, manifest, months, force=force), months

    p_dir = cfg.bronze_dir / "police"
    p_dir.mkdir(parents=True, exist_ok=True)
    latest_month = months[0]
    scope_slug = (cfg.postcode_prefix or "uk").lower()
    bronze_path = p_dir / f"police_{scope_slug}.parquet"
    version_key = f"{latest_month}:{scope_slug}"

    if not force and manifest.is_up_to_date("police_crime", version_key, bronze_path):
        console.print(f"[green]Police crime data already up to date:[/green] through {latest_month}")
        return bronze_path, months

    console.print(
        f"[cyan]Fetching 24 months of vehicle-crime & burglary ({months[-1]}..{latest_month}) from data.police.uk...[/cyan]"
    )
    records: list[dict] = []
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    mid_lon = (min_lon + max_lon) / 2.0
    mid_lat = (min_lat + max_lat) / 2.0
    sub_boxes = [
        (min_lon, min_lat, mid_lon, mid_lat),
        (mid_lon, min_lat, max_lon, mid_lat),
        (min_lon, mid_lat, mid_lon, max_lat),
        (mid_lon, mid_lat, max_lon, max_lat),
    ]

    seen_ids: set[int] = set()
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for cat in ("vehicle-crime", "burglary"):
            for ym in months:
                for sb in sub_boxes:
                    items = _fetch_crimes_bbox_api(client, cat, ym, sb)
                    for it in items:
                        cid = it.get("id")
                        if cid in seen_ids:
                            continue
                        loc = it.get("location") or {}
                        lat = loc.get("latitude")
                        lon = loc.get("longitude")
                        if lat is None or lon is None:
                            continue
                        seen_ids.add(cid)
                        records.append({"category": cat, "month": ym, "lat": float(lat), "lon": float(lon)})

    df = pl.DataFrame(records) if records else pl.DataFrame(
        schema={"category": pl.String, "month": pl.String, "lat": pl.Float64, "lon": pl.Float64}
    )
    df.write_parquet(bronze_path, compression="zstd")

    manifest.record(
        "police_crime",
        version_id=version_key,
        metadata={
            "title": f"data.police.uk Vehicle Crime & Burglary ({months[-1]} to {latest_month})",
            "latest_month": latest_month,
            "months_count": len(months),
            "record_count": df.height,
            "file": str(bronze_path.relative_to(cfg.bronze_dir)),
            "size_bytes": bronze_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved police crime records:[/green] {bronze_path} ([bold]{df.height:,}[/bold] incidents)")
    return bronze_path, months


def _kdtree_ring_counts(
    pc_xy: np.ndarray,
    crime_xy: np.ndarray | None,
    radii: tuple[float, ...],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Chunked cKDTree count for multiple concentric radii + nearest distance (1.8M-scalable)."""
    n_pc = len(pc_xy)
    counts = [np.zeros(n_pc, dtype=np.int32) for _ in radii]
    nearest_d = np.full(n_pc, np.nan, dtype=np.float64)
    if crime_xy is None or len(crime_xy) == 0:
        return counts, nearest_d

    tree = cKDTree(crime_xy)
    nearest_d, _ = tree.query(pc_xy, k=1, workers=-1)

    max_r = max(radii)
    r2_list = [r * r for r in radii]
    chunk_size = 50_000
    for start in range(0, n_pc, chunk_size):
        end = min(start + chunk_size, n_pc)
        sub_xy = pc_xy[start:end]
        nbrs = tree.query_ball_point(sub_xy, r=max_r, workers=-1)
        for off, idxs in enumerate(nbrs):
            if not idxs:
                continue
            gi = start + off
            arr = np.asarray(idxs, dtype=np.int32)
            dx = crime_xy[arr, 0] - sub_xy[off, 0]
            dy = crime_xy[arr, 1] - sub_xy[off, 1]
            d2 = dx * dx + dy * dy
            for k, r2 in enumerate(r2_list):
                counts[k][gi] = int(np.count_nonzero(d2 <= r2))
    return counts, nearest_d


def build_police_silver(cfg: PipelineConfig, bronze_path: Path, months: list[str]) -> Path:
    """Compute 12m counts & YoY trends for vehicle crime and burglary across 250m / 1km / 3km rings.

    Police Scotland does not publish to data.police.uk, so Scotland (S92000003) rows are masked to NULL
    while England, Wales, and Northern Ireland (PSNI) receive real incident counts.
    """
    onspd_path = cfg.silver_dir / "onspd.parquet"
    schema_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in schema_cols
    load_cols = ["postcode", "easting", "northing"] + (["country_code"] if has_country else [])
    spine = pl.read_parquet(onspd_path, columns=load_cols)
    n_pc = spine.height
    pc_xy_all = np.column_stack(
        (spine["easting"].to_numpy().astype(np.float64), spine["northing"].to_numpy().astype(np.float64))
    )
    if has_country:
        is_covered = (spine["country_code"] != "S92000003").fill_null(True).to_numpy()
    else:
        is_covered = np.ones(n_pc, dtype=bool)
    cov_idx = np.flatnonzero(is_covered)
    pc_xy_cov = pc_xy_all[cov_idx]

    raw = pl.read_parquet(bronze_path)
    recent_12 = set(months[:12])
    prior_12 = set(months[12:24])
    tx = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)

    def _to_xy(sub: pl.DataFrame) -> np.ndarray | None:
        if sub.height == 0:
            return None
        es, ns = tx.transform(sub["lon"].to_numpy(), sub["lat"].to_numpy())
        return np.column_stack((es, ns))

    veh_recent_xy = _to_xy(raw.filter((pl.col("category") == "vehicle-crime") & pl.col("month").is_in(recent_12)))
    veh_prior_xy = _to_xy(raw.filter((pl.col("category") == "vehicle-crime") & pl.col("month").is_in(prior_12)))
    burg_recent_xy = _to_xy(raw.filter((pl.col("category") == "burglary") & pl.col("month").is_in(recent_12)))
    burg_prior_xy = _to_xy(raw.filter((pl.col("category") == "burglary") & pl.col("month").is_in(prior_12)))

    veh_250 = np.full(n_pc, -1, dtype=np.int32)
    veh_1000 = np.full(n_pc, -1, dtype=np.int32)
    veh_3000 = np.full(n_pc, -1, dtype=np.int32)
    veh_yoy = np.full(n_pc, np.nan, dtype=np.float64)
    burg_250 = np.full(n_pc, -1, dtype=np.int32)
    burg_1000 = np.full(n_pc, -1, dtype=np.int32)
    burg_3000 = np.full(n_pc, -1, dtype=np.int32)
    burg_yoy = np.full(n_pc, np.nan, dtype=np.float64)
    dist_veh = np.full(n_pc, np.nan, dtype=np.float64)

    if len(cov_idx) > 0:
        (c_v250, c_v1000, c_v3000), c_dist_veh = _kdtree_ring_counts(pc_xy_cov, veh_recent_xy, (250.0, 1000.0, 3000.0))
        (c_v1000_prior,), _ = _kdtree_ring_counts(pc_xy_cov, veh_prior_xy, (1000.0,))
        (c_b250, c_b1000, c_b3000), _ = _kdtree_ring_counts(pc_xy_cov, burg_recent_xy, (250.0, 1000.0, 3000.0))
        (c_b1000_prior,), _ = _kdtree_ring_counts(pc_xy_cov, burg_prior_xy, (1000.0,))

        veh_250[cov_idx] = c_v250
        veh_1000[cov_idx] = c_v1000
        veh_3000[cov_idx] = c_v3000
        veh_yoy[cov_idx] = np.round((c_v1000 + 1.0) / (c_v1000_prior + 1.0), 3)
        burg_250[cov_idx] = c_b250
        burg_1000[cov_idx] = c_b1000
        burg_3000[cov_idx] = c_b3000
        burg_yoy[cov_idx] = np.round((c_b1000 + 1.0) / (c_b1000_prior + 1.0), 3)
        dist_veh[cov_idx] = np.round(c_dist_veh, 1)

    def _nullable_i32(arr: np.ndarray) -> pl.Series:
        return pl.Series(arr).replace(-1, None).cast(pl.Int32)

    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            "crime_vehicle_250m_12m": _nullable_i32(veh_250),
            "crime_vehicle_1000m_12m": _nullable_i32(veh_1000),
            "crime_vehicle_3000m_12m": _nullable_i32(veh_3000),
            "crime_vehicle_yoy_ratio_1000m": veh_yoy,
            "crime_burglary_250m_12m": _nullable_i32(burg_250),
            "crime_burglary_1000m_12m": _nullable_i32(burg_1000),
            "crime_burglary_3000m_12m": _nullable_i32(burg_3000),
            "crime_burglary_yoy_ratio_1000m": burg_yoy,
            "crime_dist_nearest_vehicle_m": dist_veh,
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    silver_path = cfg.silver_dir / "police.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver Police Crime features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features; covered={len(cov_idx):,})"
    )
    return silver_path


def run_police(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    spine = pl.read_parquet(onspd_path, columns=["easting", "northing"])
    use_bulk = cfg.postcode_prefix is None or spine.height > 20_000

    pad = 3200.0
    min_e, max_e = float(spine["easting"].min()) - pad, float(spine["easting"].max()) + pad
    min_n, max_n = float(spine["northing"].min()) - pad, float(spine["northing"].max()) + pad
    b2w = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    lons, lats = b2w.transform([min_e, max_e, min_e, max_e], [min_n, min_n, max_n, max_n])
    bbox_wgs84 = (min(lons), min(lats), max(lons), max(lats))

    bronze_path, months = download_police_crimes(
        cfg, manifest, bbox_wgs84, use_bulk_archive=use_bulk, force=force
    )
    return build_police_silver(cfg, bronze_path, months)
