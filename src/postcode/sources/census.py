"""ONS Census 2021 (Output Area) bulk fetcher and Silver feature builder."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import duckdb
import httpx
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

NOMIS_BASE = "https://www.nomisweb.co.uk/output/census/2021"
CENSUS_TABLES = {
    "ts006": f"{NOMIS_BASE}/census2021-ts006.zip",  # Population density
    "ts045": f"{NOMIS_BASE}/census2021-ts045.zip",  # Car or van availability
    "ts061": f"{NOMIS_BASE}/census2021-ts061.zip",  # Method of travel to work
    "ts058": f"{NOMIS_BASE}/census2021-ts058.zip",  # Distance travelled to work
}

console = Console()


def download_census(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> dict[str, Path]:
    """Download Nomis ONS Census 2021 OA bulk ZIP archives and extract *-oa.csv files."""
    cfg.ensure_dirs()
    bronze_dir = cfg.bronze_dir / "census"
    extract_dir = bronze_dir / "extracted"
    bronze_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    version_parts: list[str] = []
    zip_paths: dict[str, Path] = {code: bronze_dir / f"census2021-{code}.zip" for code in CENSUS_TABLES}

    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for code, url in CENSUS_TABLES.items():
            try:
                head = client.head(url)
                if head.status_code == 200:
                    tag = (head.headers.get("etag") or head.headers.get("last-modified") or "").strip('"')
                    version_parts.append(f"{code}:{tag or '2021-nomis-v1'}")
                else:
                    version_parts.append(f"{code}:2021-nomis-v1")
            except Exception:
                version_parts.append(f"{code}:2021-nomis-v1")

        version_id = "|".join(version_parts)
        all_exist = all(p.exists() and p.stat().st_size > 0 for p in zip_paths.values())

        if not force and all_exist and manifest.is_up_to_date("census2021", version_id, zip_paths["ts006"]):
            console.print(f"[green]ONS Census 2021 already up to date[/green] ({len(CENSUS_TABLES)} tables)")
        else:
            for code, url in CENSUS_TABLES.items():
                zp = zip_paths[code]
                if not force and zp.exists() and zp.stat().st_size > 0:
                    console.print(f"[green]Using cached Census ZIP:[/green] {zp.name}")
                    continue
                console.print(f"[cyan]Downloading Nomis Census 2021 {code.upper()}...[/cyan]")
                tmp = zp.with_suffix(".zip.part")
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
                            task = progress.add_task(zp.name, total=total or None)
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                f.write(chunk)
                                progress.update(task, advance=len(chunk))
                    tmp.replace(zp)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise

            total_bytes = sum(p.stat().st_size for p in zip_paths.values())
            manifest.record(
                "census2021",
                version_id=version_id,
                metadata={
                    "title": "ONS Census 2021 Bulk OA Tables (TS006, TS045, TS061, TS058)",
                    "tables": list(CENSUS_TABLES.keys()),
                    "size_bytes": total_bytes,
                },
            )
            console.print(f"[green]Saved Census 2021 ZIPs:[/green] {total_bytes / 1_048_576:.1f} MB")

    extracted: dict[str, Path] = {}
    for code, zp in zip_paths.items():
        with zipfile.ZipFile(zp, "r") as zf:
            oa_members = [
                n for n in zf.namelist()
                if n.lower().endswith("-oa.csv")
                and "lsoa" not in n.lower()
                and "msoa" not in n.lower()
            ]
            if not oa_members:
                raise RuntimeError(f"No Output Area CSV (*-oa.csv) found inside {zp.name}: {zf.namelist()}")
            member = oa_members[0]
            target = extract_dir / Path(member).name
            if force or not target.exists() or target.stat().st_size == 0:
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
            extracted[code] = target

    return extracted


def _find_col(header: list[str], *substrings: str) -> str:
    """Locate the first CSV column header containing all substrings (case-insensitive)."""
    for col in header:
        low = col.lower()
        if all(sub.lower() in low for sub in substrings):
            return col
    raise RuntimeError(f"Column matching {substrings!r} not found in Census header: {header}")


def _read_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def _ratio_clamp01_sql(num_expr: str, denom_expr: str) -> str:
    return (
        f"CASE WHEN ({denom_expr}) > 0 "
        f"THEN LEAST(1.0, GREATEST(0.0, ({num_expr}) / ({denom_expr}))) "
        f"ELSE NULL END"
    )


def _sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_census_silver(cfg: PipelineConfig, extracted_files: dict[str, Path]) -> Path:
    """Join Nomis Census 2021 OA tables onto ONSPD via oa21_code and build Silver features."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    ts006_path = extracted_files["ts006"]
    ts045_path = extracted_files["ts045"]
    ts061_path = extracted_files["ts061"]
    ts058_path = extracted_files["ts058"]

    h006 = _read_header(ts006_path)
    h045 = _read_header(ts045_path)
    h061 = _read_header(ts061_path)
    h058 = _read_header(ts058_path)

    # TS006: Population density
    c_006_geo = _sql_ident(_find_col(h006, "geography code"))
    c_006_dens = _sql_ident(_find_col(h006, "population density"))

    # TS045: Car or van availability
    c_045_geo = _sql_ident(_find_col(h045, "geography code"))
    c_045_tot = _sql_ident(_find_col(h045, "total"))
    c_045_0 = _sql_ident(_find_col(h045, "no cars or vans"))
    c_045_1 = _sql_ident(_find_col(h045, "1 car or van"))
    c_045_2 = _sql_ident(_find_col(h045, "2 cars or vans"))
    c_045_3 = _sql_ident(_find_col(h045, "3 or more cars or vans"))

    # TS061: Method of travel to work
    c_061_geo = _sql_ident(_find_col(h061, "geography code"))
    c_061_tot = _sql_ident(_find_col(h061, "total"))
    c_061_wfh = _sql_ident(_find_col(h061, "from home"))
    c_061_tube = _sql_ident(_find_col(h061, "underground"))
    c_061_train = _sql_ident(_find_col(h061, "train"))
    c_061_bus = _sql_ident(_find_col(h061, "bus"))
    c_061_car = _sql_ident(_find_col(h061, "driving a car or van"))
    c_061_bike = _sql_ident(_find_col(h061, "bicycle"))
    c_061_foot = _sql_ident(_find_col(h061, "on foot"))

    # TS058: Distance travelled to work
    c_058_geo = _sql_ident(_find_col(h058, "geography code"))
    c_058_tot = _sql_ident(_find_col(h058, "total"))
    c_058_lt2 = _sql_ident(_find_col(h058, "less than 2km"))
    c_058_2_5 = _sql_ident(_find_col(h058, "2km to less than 5km"))
    c_058_5_10 = _sql_ident(_find_col(h058, "5km to less than 10km"))
    c_058_10_20 = _sql_ident(_find_col(h058, "10km to less than 20km"))
    c_058_20_30 = _sql_ident(_find_col(h058, "20km to less than 30km"))
    c_058_30_40 = _sql_ident(_find_col(h058, "30km to less than 40km"))
    c_058_40_60 = _sql_ident(_find_col(h058, "40km to less than 60km"))
    c_058_60p = _sql_ident(_find_col(h058, "60km and over"))

    silver_path = cfg.silver_dir / "census.parquet"
    query = f"""
    COPY (
        WITH spine AS (
            SELECT postcode, TRIM(CAST(oa21_code AS VARCHAR)) AS oa21_code
            FROM read_parquet('{onspd_path.as_posix()}')
        ),
        t006 AS (
            SELECT
                TRIM(CAST({c_006_geo} AS VARCHAR)) AS oa,
                TRY_CAST({c_006_dens} AS DOUBLE) AS pop_dens
            FROM read_csv_auto('{ts006_path.as_posix()}', header=true, all_varchar=true)
        ),
        t045 AS (
            SELECT
                TRIM(CAST({c_045_geo} AS VARCHAR)) AS oa,
                TRY_CAST({c_045_tot} AS DOUBLE) AS tot_hh,
                COALESCE(TRY_CAST({c_045_0} AS DOUBLE), 0.0) AS c0,
                COALESCE(TRY_CAST({c_045_1} AS DOUBLE), 0.0) AS c1,
                COALESCE(TRY_CAST({c_045_2} AS DOUBLE), 0.0) AS c2,
                COALESCE(TRY_CAST({c_045_3} AS DOUBLE), 0.0) AS c3
            FROM read_csv_auto('{ts045_path.as_posix()}', header=true, all_varchar=true)
        ),
        t061 AS (
            SELECT
                TRIM(CAST({c_061_geo} AS VARCHAR)) AS oa,
                TRY_CAST({c_061_tot} AS DOUBLE) AS tot_emp,
                COALESCE(TRY_CAST({c_061_wfh} AS DOUBLE), 0.0) AS wfh,
                COALESCE(TRY_CAST({c_061_tube} AS DOUBLE), 0.0)
                  + COALESCE(TRY_CAST({c_061_train} AS DOUBLE), 0.0)
                  + COALESCE(TRY_CAST({c_061_bus} AS DOUBLE), 0.0) AS transit,
                COALESCE(TRY_CAST({c_061_car} AS DOUBLE), 0.0) AS car,
                COALESCE(TRY_CAST({c_061_bike} AS DOUBLE), 0.0)
                  + COALESCE(TRY_CAST({c_061_foot} AS DOUBLE), 0.0) AS active
            FROM read_csv_auto('{ts061_path.as_posix()}', header=true, all_varchar=true)
        ),
        t058 AS (
            SELECT
                TRIM(CAST({c_058_geo} AS VARCHAR)) AS oa,
                TRY_CAST({c_058_tot} AS DOUBLE) AS tot_emp,
                COALESCE(TRY_CAST({c_058_lt2} AS DOUBLE), 0.0) AS b1,
                COALESCE(TRY_CAST({c_058_2_5} AS DOUBLE), 0.0) AS b2,
                COALESCE(TRY_CAST({c_058_5_10} AS DOUBLE), 0.0) AS b3,
                COALESCE(TRY_CAST({c_058_10_20} AS DOUBLE), 0.0) AS b4,
                COALESCE(TRY_CAST({c_058_20_30} AS DOUBLE), 0.0) AS b5,
                COALESCE(TRY_CAST({c_058_30_40} AS DOUBLE), 0.0) AS b6,
                COALESCE(TRY_CAST({c_058_40_60} AS DOUBLE), 0.0) AS b7,
                COALESCE(TRY_CAST({c_058_60p} AS DOUBLE), 0.0) AS b8
            FROM read_csv_auto('{ts058_path.as_posix()}', header=true, all_varchar=true)
        )
        SELECT
            s.postcode,
            ROUND(CASE WHEN isnan(t006.pop_dens) THEN NULL ELSE t006.pop_dens END, 1) AS census_pop_density_per_km2,
            CAST(t045.tot_hh AS INTEGER) AS census_households_oa,
            ROUND((1.0 * t045.c1 + 2.0 * t045.c2 + 3.2 * t045.c3) / NULLIF(t045.tot_hh, 0.0), 3) AS census_cars_per_household,
            ROUND({_ratio_clamp01_sql('t045.c0', 't045.tot_hh')}, 4) AS census_pct_hh_no_car,
            ROUND({_ratio_clamp01_sql('t045.c1', 't045.tot_hh')}, 4) AS census_pct_hh_1_car,
            ROUND({_ratio_clamp01_sql('(t045.c2 + t045.c3)', 't045.tot_hh')}, 4) AS census_pct_hh_2plus_cars,
            ROUND({_ratio_clamp01_sql('t045.c3', 't045.tot_hh')}, 4) AS census_pct_hh_3plus_cars,
            ROUND({_ratio_clamp01_sql('t061.wfh', 't061.tot_emp')}, 4) AS census_pct_wfh,
            ROUND({_ratio_clamp01_sql('t061.car', 't061.tot_emp')}, 4) AS census_pct_commute_car,
            ROUND({_ratio_clamp01_sql('t061.transit', 't061.tot_emp')}, 4) AS census_pct_commute_public_transit,
            ROUND({_ratio_clamp01_sql('t061.active', 't061.tot_emp')}, 4) AS census_pct_commute_active,
            ROUND({_ratio_clamp01_sql('(t058.b1 + t058.b2)', 't058.tot_emp')}, 4) AS census_pct_commute_under_5km,
            ROUND({_ratio_clamp01_sql('(t058.b5 + t058.b6 + t058.b7 + t058.b8)', 't058.tot_emp')}, 4) AS census_pct_commute_20km_plus,
            ROUND(
                (1.0 * t058.b1 + 3.5 * t058.b2 + 7.5 * t058.b3 + 15.0 * t058.b4
                 + 25.0 * t058.b5 + 35.0 * t058.b6 + 50.0 * t058.b7 + 75.0 * t058.b8)
                / NULLIF(t058.b1 + t058.b2 + t058.b3 + t058.b4 + t058.b5 + t058.b6 + t058.b7 + t058.b8, 0.0),
                1
            ) AS census_commute_dist_est_km
        FROM spine s
        LEFT JOIN t006 ON s.oa21_code = t006.oa
        LEFT JOIN t045 ON s.oa21_code = t045.oa
        LEFT JOIN t061 ON s.oa21_code = t061.oa
        LEFT JOIN t058 ON s.oa21_code = t058.oa
        ORDER BY s.postcode
    ) TO '{silver_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    con = duckdb.connect()
    try:
        con.execute(query)
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{silver_path.as_posix()}')").fetchall()[0][0]
        matched = con.sql(
            f"SELECT COUNT(*) FROM read_parquet('{silver_path.as_posix()}') WHERE census_households_oa IS NOT NULL"
        ).fetchall()[0][0]
    finally:
        con.close()

    console.print(
        f"[green]Built Silver Census 2021 features:[/green] {silver_path} "
        f"([bold]{row_count:,}[/bold] postcodes × 14 features; matched {matched:,} E&W postcodes)"
    )
    return silver_path


def run_census(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    extracted = download_census(cfg, manifest, force=force)
    return build_census_silver(cfg, extracted)
