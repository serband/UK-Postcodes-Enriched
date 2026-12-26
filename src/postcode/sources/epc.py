"""UK Domestic Energy Performance Certificates (EPC Open Data, England & Wales) fetcher and Silver builder."""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import zipfile

import duckdb
import httpx
import py7zr
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from postcode.config import PROJECT_ROOT, PipelineConfig
from postcode.manifest import Manifest

EPC_INFO_URL = "https://api.get-energy-performance-data.communities.gov.uk/api/files/domestic/csv/info"
EPC_DOWNLOAD_URL = "https://api.get-energy-performance-data.communities.gov.uk/api/files/domestic/csv"
SCOTLAND_SEARCH_URL = "https://data.gov.scot/data"

console = Console()


class MissingEpcTokenError(RuntimeError):
    """Raised when no EPC_API_TOKEN is configured and no local bulk file is present."""


def _load_epc_token() -> str | None:
    """Read EPC_API_TOKEN from environment or gitignored repo-root .env file."""
    env_val = os.environ.get("EPC_API_TOKEN", "").strip().strip('"').strip("'")
    if env_val:
        return env_val

    dotenv_path = PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        return None

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "EPC_API_TOKEN":
            cleaned = v.strip().strip('"').strip("'")
            return cleaned or None
    return None


def _is_non_cert_filename(name: str) -> bool:
    low = name.lower()
    return "recommendation" in low or "schema" in low


def _find_local_epc_source(epc_dir: Path) -> Path | None:
    """Return an existing local E&W EPC ZIP or certificate CSV directory if present."""
    search_dirs = [epc_dir, epc_dir.parent / "domestic-csv"]
    for d in search_dirs:
        if not d.exists():
            continue
        zips = sorted(p for p in d.glob("*.zip") if "scotland" not in p.name.lower())
        if zips:
            return zips[-1]
        csvs = [
            p
            for p in d.rglob("*.csv")
            if not _is_non_cert_filename(p.name)
            and "scotland_extracted" not in p.parts
        ]
        if csvs:
            return d
    return None


def _local_version_id(local: Path) -> str:
    if local.is_file():
        return f"local:{local.name}:{local.stat().st_size}"
    csvs = sorted(
        p
        for p in local.rglob("*.csv")
        if not _is_non_cert_filename(p.name) and "scotland_extracted" not in p.parts
    )
    total_size = sum(p.stat().st_size for p in csvs)
    return f"local:{local.name}:{len(csvs)}files:{total_size}"


def download_epc(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Use a local EPC drop-in first when present (unless --force); otherwise download via GOV.UK API."""
    cfg.ensure_dirs()
    epc_dir = cfg.bronze_dir / "epc"
    epc_dir.mkdir(parents=True, exist_ok=True)
    zip_path = epc_dir / "domestic_epc.zip"

    local = _find_local_epc_source(epc_dir)
    existing_entry = manifest.get("epc_domestic")
    # Check if a manual local file exists (i.e., not the API-managed domestic_epc.zip already recorded from the API)
    is_api_managed_zip = (
        local is not None
        and local == zip_path
        and existing_entry is not None
        and not str(existing_entry.get("version_id", "")).startswith("local:")
    )

    if not force and local is not None and not is_api_managed_zip:
        version_id = _local_version_id(local)
        if not manifest.is_up_to_date("epc_domestic", version_id, local):
            size_bytes = (
                local.stat().st_size
                if local.is_file()
                else sum(p.stat().st_size for p in local.rglob("*.csv") if not _is_non_cert_filename(p.name))
            )
            rel_file = (
                str(local.relative_to(cfg.bronze_dir))
                if local.is_relative_to(cfg.bronze_dir)
                else str(local)
            )
            manifest.record(
                "epc_domestic",
                version_id=version_id,
                metadata={
                    "title": "MHCLG Domestic EPC Certificates (local drop-in)",
                    "file": rel_file,
                    "size_bytes": size_bytes,
                },
            )
        console.print(f"[green]Using local EPC drop-in file(s):[/green] {local}")
        return local

    token = _load_epc_token()
    if not token:
        if local is not None:
            console.print(f"[green]Using local EPC drop-in file(s):[/green] {local}")
            return local
        raise MissingEpcTokenError(
            "EPC_API_TOKEN not set. Paste your GOV.UK One Login bearer token into `.env` "
            "(or set the EPC_API_TOKEN environment variable), or drop bulk domestic CSV/ZIP files into data/bronze/epc/."
        )

    headers = {"Authorization": f"Bearer {token}"}
    version_id: str | None = None
    info_meta: dict = {}

    # 1. Probe /info metadata endpoint for release version tracking
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            info_resp = client.get(EPC_INFO_URL, headers=headers)
            if info_resp.status_code == 200:
                payload = info_resp.json()
                info_meta = payload if isinstance(payload, dict) else {"raw": payload}
                data_obj = info_meta.get("data", info_meta) if isinstance(info_meta, dict) else {}
                if isinstance(data_obj, dict):
                    parts = [
                        str(data_obj.get(k, ""))
                        for k in ("lastUpdated", "last_updated", "fileSize", "file_size", "etag", "fileName", "file_name")
                        if data_obj.get(k) is not None
                    ]
                    version_id = "|".join(parts) if parts else hashlib.sha256(info_resp.content).hexdigest()[:16]
                else:
                    version_id = hashlib.sha256(info_resp.content).hexdigest()[:16]
            else:
                console.print(
                    f"[yellow]EPC /info endpoint returned HTTP {info_resp.status_code}; proceeding directly to download.[/yellow]"
                )
    except Exception as exc:
        console.print(f"[yellow]EPC /info probe failed ({exc}); proceeding directly to download.[/yellow]")

    if not force and version_id and manifest.is_up_to_date("epc_domestic", version_id, zip_path):
        console.print(f"[green]EPC Domestic archive already up to date[/green] ({version_id})")
        return zip_path

    # 2. Download bulk archive WITHOUT forwarding Authorization header to pre-signed S3 redirects
    console.print("[cyan]Downloading UK Domestic EPC bulk archive from GOV.UK API...[/cyan]")
    tmp_path = zip_path.with_suffix(".zip.part")
    try:
        with httpx.Client(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=False) as api_client:
            resp = api_client.get(EPC_DOWNLOAD_URL, headers=headers)
            if resp.status_code in (301, 302, 303, 307, 308):
                redirect_url = resp.headers.get("location")
                if not redirect_url:
                    raise RuntimeError(f"EPC API returned redirect {resp.status_code} without Location header.")
                resp.close()
                # Follow pre-signed S3 URL in a clean client WITHOUT Bearer Authorization header
                with httpx.Client(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as dl_client:
                    with dl_client.stream("GET", redirect_url) as dl:
                        dl.raise_for_status()
                        total = int(dl.headers.get("content-length", 0))
                        _stream_to_file(dl, tmp_path, zip_path.name, total)
                        if not version_id:
                            version_id = (dl.headers.get("etag") or dl.headers.get("last-modified") or "").strip('"')
            else:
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
                if not version_id:
                    version_id = (resp.headers.get("etag") or resp.headers.get("last-modified") or "").strip('"')
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(zip_path)
    manifest.record(
        "epc_domestic",
        version_id=version_id or f"size:{zip_path.stat().st_size}",
        metadata={
            "title": "MHCLG Domestic EPC Certificates (England & Wales)",
            "download_url": EPC_DOWNLOAD_URL,
            "file": str(zip_path.relative_to(cfg.bronze_dir)),
            "size_bytes": zip_path.stat().st_size,
            "info": info_meta,
        },
    )
    console.print(f"[green]Saved Domestic EPC archive:[/green] {zip_path}")
    return zip_path


def _stream_to_file(resp: httpx.Response, tmp_path: Path, label: str, total: int) -> None:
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
        task = progress.add_task(label, total=total or None)
        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
            f.write(chunk)
            progress.update(task, advance=len(chunk))


def download_scotland_epc(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Auto-discover and download the latest Scottish Domestic EPC Extended Historic .7z archive."""
    cfg.ensure_dirs()
    epc_dir = cfg.bronze_dir / "epc"
    epc_dir.mkdir(parents=True, exist_ok=True)
    archive_path = epc_dir / "scotland_epc.7z"

    with httpx.Client(timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True) as client:
        r = client.get(SCOTLAND_SEARCH_URL, params={"q": "domestic energy performance certificates"})
        r.raise_for_status()
        ds_links = sorted(
            set(
                re.findall(
                    r'href="(/dataset/domestic_energy_performance_certificates___extended_historic_dataset[^"]*)"',
                    r.text,
                )
            )
        )
        if not ds_links:
            ds_links = sorted(
                set(
                    re.findall(
                        r'href="(/dataset/domestic_energy_performance_certificates___dataset_to_[^"]*)"',
                        r.text,
                    )
                )
            )
        if not ds_links:
            raise RuntimeError("Could not locate Scottish Domestic EPC dataset link on data.gov.scot.")

        ds_slug = ds_links[-1]
        ds_url = f"https://data.gov.scot{ds_slug}"
        rd = client.get(ds_url)
        rd.raise_for_status()
        dl_links = sorted(
            set(re.findall(r'href="(/dataset/[^"]+/resource/([0-9a-f-]{36})/download)"', rd.text))
        )
        if not dl_links:
            raise RuntimeError(f"Could not locate resource download link on {ds_url}.")

        dl_path, resource_uuid = dl_links[0]
        dl_url = f"https://data.gov.scot{dl_path}"
        version_id = f"scotland:{resource_uuid}"

        if not force and manifest.is_up_to_date("epc_scotland", version_id, archive_path):
            console.print(f"[green]Scottish EPC archive already up to date[/green] ({resource_uuid})")
            return archive_path

        console.print("[cyan]Downloading Scottish Domestic EPC Extended Historic archive (.7z)...[/cyan]")
        tmp_path = archive_path.with_suffix(".7z.part")
        try:
            with client.stream("GET", dl_url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                _stream_to_file(resp, tmp_path, archive_path.name, total)
            tmp_path.replace(archive_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    manifest.record(
        "epc_scotland",
        version_id=version_id,
        metadata={
            "title": "Scottish Domestic EPC Extended Historic Dataset (data.gov.scot)",
            "dataset_url": ds_url,
            "download_url": dl_url,
            "file": str(archive_path.relative_to(cfg.bronze_dir)),
            "size_bytes": archive_path.stat().st_size,
        },
    )
    console.print(f"[green]Saved Scottish EPC archive:[/green] {archive_path}")
    return archive_path


def _normalize_age_band_sql(col_expr: str) -> str:
    """Map E&W and Scottish EPC CONSTRUCTION_AGE_BAND strings (and single-year values) into era buckets."""
    c = f"LOWER(COALESCE({col_expr}, ''))"
    yr = f"TRY_CAST(TRIM({col_expr}) AS INTEGER)"
    return f"""
        CASE
            WHEN {c} LIKE '%before 1900%' OR {c} LIKE '%before 1919%' OR {yr} < 1900 THEN 'pre_1900'
            WHEN {c} LIKE '%1900-1929%' OR {c} LIKE '%1900 - 1929%' OR {c} LIKE '%1919-1929%' OR {yr} BETWEEN 1900 AND 1929 THEN '1900_1929'
            WHEN {c} LIKE '%1930-1949%' OR {c} LIKE '%1930 - 1949%' OR {yr} BETWEEN 1930 AND 1949 THEN '1930_1949'
            WHEN {c} LIKE '%1950-1966%' OR {c} LIKE '%1950 - 1966%' OR {c} LIKE '%1950-1964%' OR {yr} BETWEEN 1950 AND 1966 THEN '1950_1966'
            WHEN {c} LIKE '%1967-1975%' OR {c} LIKE '%1976-1982%' OR {c} LIKE '%1967-1982%'
                 OR {c} LIKE '%1965-1975%' OR {c} LIKE '%1976-1983%' OR {yr} BETWEEN 1967 AND 1982 THEN '1967_1982'
            WHEN {c} LIKE '%1983-1990%' OR {c} LIKE '%1991-1995%' OR {c} LIKE '%1983-1995%'
                 OR {c} LIKE '%1984-1991%' OR {c} LIKE '%1992-1998%' OR {yr} BETWEEN 1983 AND 1995 THEN '1983_1995'
            WHEN {c} LIKE '%1996-2002%' OR {c} LIKE '%2003-2006%' OR {c} LIKE '%1996-2006%'
                 OR {c} LIKE '%1999-2002%' OR {c} LIKE '%2003-2007%' OR {yr} BETWEEN 1996 AND 2006 THEN '1996_2006'
            WHEN {c} LIKE '%2007%' OR {c} LIKE '%2008%' OR {c} LIKE '%2012%' OR {c} LIKE '%202%'
                 OR {c} LIKE '%onwards%' OR {yr} >= 2007 THEN '2007_plus'
            ELSE NULL
        END
    """


def _is_certificate_csv(csv_path: Path) -> bool:
    """Return True if CSV header looks like a domestic EPC certificates table (not recommendations/schema)."""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
    except Exception:
        return False
    upper = {c.strip().upper() for c in header}
    return "POSTCODE" in upper and "PROPERTY_TYPE" in upper


def _collect_certificate_csvs(
    source_path: Path,
    cfg: PipelineConfig,
    extract_subdir: str = "extracted",
    exclude_scotland: bool = False,
) -> list[Path]:
    """Extract ZIP/.7z if needed and return all domestic certificate CSV paths."""
    if source_path.is_file() and source_path.suffix.lower() == ".7z":
        extract_dir = cfg.bronze_dir / "epc" / extract_subdir
        marker = extract_dir / f".extracted_{source_path.name}_{source_path.stat().st_size}"
        if not marker.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            console.print(f"[cyan]Extracting certificate CSVs from {source_path.name}...[/cyan]")
            with py7zr.SevenZipFile(source_path, mode="r") as zf:
                targets = [
                    m
                    for m in zf.getnames()
                    if m.lower().endswith(".csv")
                    and "recommendation" not in m.lower()
                    and "schema" not in m.lower()
                ]
                zf.extract(path=extract_dir, targets=targets)
            marker.write_text("ok\n", encoding="utf-8")
        search_root = extract_dir
    elif source_path.is_file() and source_path.suffix.lower() == ".zip":
        extract_dir = cfg.bronze_dir / "epc" / extract_subdir
        marker = extract_dir / f".extracted_{source_path.name}_{source_path.stat().st_size}"
        if not marker.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            console.print(f"[cyan]Extracting certificate CSVs from {source_path.name}...[/cyan]")
            with zipfile.ZipFile(source_path, "r") as zf:
                members = [
                    m
                    for m in zf.namelist()
                    if m.lower().endswith(".csv")
                    and "recommendation" not in m.lower()
                    and "schema" not in m.lower()
                ]
                for m in members:
                    zf.extract(m, path=extract_dir)
            marker.write_text("ok\n", encoding="utf-8")
        search_root = extract_dir
    elif source_path.is_file() and source_path.suffix.lower() == ".csv":
        return [source_path] if _is_certificate_csv(source_path) else []
    else:
        search_root = source_path

    candidates = sorted(
        p
        for p in search_root.rglob("*.csv")
        if not _is_non_cert_filename(p.name)
        and (not exclude_scotland or "scotland_extracted" not in p.parts)
    )
    return [p for p in candidates if _is_certificate_csv(p)]


def _read_header_map(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    return {c.strip().upper(): c.strip() for c in header}


def _pick(hmap: dict[str, str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c.upper() in hmap:
            return hmap[c.upper()]
    return None


def _build_epc_raw_select(csv_files: list[Path], hmap: dict[str, str], strict_mode: bool = True) -> str:
    """Build a DuckDB SELECT projecting E&W or Scottish EPC CSVs onto canonical columns."""
    c_pc = _pick(hmap, ["POSTCODE"])
    c_uprn = _pick(hmap, ["UPRN", "OSG_REFERENCE_NUMBER"])
    c_bref = _pick(hmap, ["BUILDING_REFERENCE_NUMBER"])
    c_addr = _pick(hmap, ["ADDRESS1", "ADDRESS"])
    c_lmk = _pick(hmap, ["LMK_KEY", "CERTIFICATE_NUMBER", "REPORT_REFERENCE_NUMBER"])
    c_date = _pick(hmap, ["LODGEMENT_DATE", "LODGEMENT_DATETIME", "INSPECTION_DATE"])
    c_ptype = _pick(hmap, ["PROPERTY_TYPE"])
    c_bform = _pick(hmap, ["BUILT_FORM"])
    c_area = _pick(hmap, ["TOTAL_FLOOR_AREA"])
    c_rooms = _pick(hmap, ["NUMBER_HABITABLE_ROOMS"])
    c_age = _pick(hmap, ["CONSTRUCTION_AGE_BAND"])
    c_tenure = _pick(hmap, ["TENURE"])
    c_sap = _pick(hmap, ["CURRENT_ENERGY_EFFICIENCY"])

    if not c_pc or not c_ptype:
        raise RuntimeError(f"Unexpected EPC CSV schema in {csv_files[0]}. Columns: {sorted(hmap.keys())[:25]}")

    def col_str(col: str | None) -> str:
        return f'NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\')' if col else "NULL::VARCHAR"

    def col_dbl(col: str | None) -> str:
        return f'TRY_CAST(NULLIF(TRIM(CAST("{col}" AS VARCHAR)), \'\') AS DOUBLE)' if col else "NULL::DOUBLE"

    norm_pc = f"UPPER(REGEXP_REPLACE(TRIM(CAST(\"{c_pc}\" AS VARCHAR)), '\\s+', ' '))"
    dedup_parts = []
    if c_uprn:
        dedup_parts.append(col_str(c_uprn))
    if c_bref:
        dedup_parts.append(col_str(c_bref))
    if c_addr:
        dedup_parts.append(f"CASE WHEN {col_str(c_addr)} IS NOT NULL THEN {norm_pc} || '|' || LOWER({col_str(c_addr)}) END")
    if c_lmk:
        dedup_parts.append(col_str(c_lmk))
    dedup_key = f"COALESCE({', '.join(dedup_parts)})" if dedup_parts else f"{norm_pc} || '|' || ROW_NUMBER() OVER ()"
    order_expr = f"COALESCE({col_str(c_date)}, '')" if c_date else "''"
    age_sql = _normalize_age_band_sql(col_str(c_age))
    file_list_sql = ", ".join(f"'{p.as_posix()}'" for p in csv_files)
    strict_opt = "true" if strict_mode else "false"

    return f"""
        SELECT
            {norm_pc} AS postcode,
            SPLIT_PART({norm_pc}, ' ', 1) AS postcode_district,
            SPLIT_PART({norm_pc}, ' ', 1) || ' ' || LEFT(SPLIT_PART({norm_pc}, ' ', 2), 1) AS postcode_sector,
            {dedup_key} AS prop_key,
            {order_expr} AS lodgement_dt,
            LOWER(TRIM(COALESCE({col_str(c_ptype)}, ''))) AS ptype,
            LOWER(TRIM(COALESCE({col_str(c_bform)}, ''))) AS bform,
            {col_dbl(c_area)} AS floor_area,
            {col_dbl(c_rooms)} AS rooms,
            {age_sql} AS age_band,
            LOWER(TRIM(COALESCE({col_str(c_tenure)}, ''))) AS tenure,
            {col_dbl(c_sap)} AS sap
        FROM read_csv_auto([{file_list_sql}], all_varchar=true, header=true, union_by_name=true, ignore_errors=true, strict_mode={strict_opt})
        WHERE {norm_pc} IS NOT NULL
          AND SPLIT_PART({norm_pc}, ' ', 1) IN (SELECT postcode_district FROM districts)
    """


def build_epc_silver(
    cfg: PipelineConfig,
    source_path: Path,
    scot_source_path: Path | None = None,
    min_certs: int = 3,
) -> Path:
    """Deduplicate E&W (+ optional Scottish) domestic EPCs and aggregate to postcode (sector/district fallback)."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    ew_csvs = _collect_certificate_csvs(source_path, cfg, extract_subdir="extracted", exclude_scotland=True)
    if not ew_csvs:
        raise RuntimeError(f"No domestic EPC certificate CSVs found under {source_path}.")

    raw_selects = [_build_epc_raw_select(ew_csvs, _read_header_map(ew_csvs[-1]), strict_mode=True)]
    console.print(f"[cyan]Processing {len(ew_csvs)} E&W EPC certificate CSV file(s) with DuckDB...[/cyan]")

    if scot_source_path is not None:
        scot_csvs = _collect_certificate_csvs(scot_source_path, cfg, extract_subdir="scotland_extracted")
        if scot_csvs:
            console.print(f"[cyan]Merging {len(scot_csvs)} Scottish EPC certificate CSV file(s)...[/cyan]")
            raw_selects.append(_build_epc_raw_select(scot_csvs, _read_header_map(scot_csvs[-1]), strict_mode=False))

    raw_union_sql = "\nUNION ALL\n".join(raw_selects)

    ppd_path = cfg.silver_dir / "ppd.parquet"
    if ppd_path.exists():
        ppd_join_sql = f"LEFT JOIN read_parquet('{ppd_path.as_posix()}') ppd ON base.postcode = ppd.postcode"
        price_sqm_expr = (
            "ROUND(ppd.ppd_median_price / NULLIF(base.epc_floor_area_median_sqm, 0), 0) AS epc_price_per_sqm"
        )
    else:
        ppd_join_sql = ""
        price_sqm_expr = "NULL::DOUBLE AS epc_price_per_sqm"

    silver_path = cfg.silver_dir / "epc.parquet"
    agg_cols = """
        COUNT(*)::INTEGER AS certs,
        AVG(CASE WHEN ptype = 'house' THEN 1.0 ELSE 0.0 END) AS pct_house,
        AVG(CASE WHEN ptype = 'bungalow' THEN 1.0 ELSE 0.0 END) AS pct_bungalow,
        AVG(CASE WHEN ptype = 'flat' THEN 1.0 ELSE 0.0 END) AS pct_flat,
        AVG(CASE WHEN ptype = 'maisonette' THEN 1.0 ELSE 0.0 END) AS pct_maisonette,
        AVG(CASE WHEN bform = 'detached' THEN 1.0 WHEN bform IN ('semi-detached', 'mid-terrace', 'end-terrace', 'enclosed mid-terrace', 'enclosed end-terrace') THEN 0.0 END) AS pct_detached,
        AVG(CASE WHEN bform = 'semi-detached' THEN 1.0 WHEN bform IN ('detached', 'mid-terrace', 'end-terrace', 'enclosed mid-terrace', 'enclosed end-terrace') THEN 0.0 END) AS pct_semi,
        AVG(CASE WHEN bform IN ('mid-terrace', 'end-terrace', 'enclosed mid-terrace', 'enclosed end-terrace') THEN 1.0 WHEN bform IN ('detached', 'semi-detached') THEN 0.0 END) AS pct_terraced,
        MEDIAN(CASE WHEN floor_area BETWEEN 10 AND 1500 THEN floor_area END) AS floor_area_med,
        (QUANTILE_CONT(CASE WHEN floor_area BETWEEN 10 AND 1500 THEN floor_area END, 0.75)
         - QUANTILE_CONT(CASE WHEN floor_area BETWEEN 10 AND 1500 THEN floor_area END, 0.25)) AS floor_area_iqr,
        MEDIAN(CASE WHEN rooms BETWEEN 1 AND 30 THEN rooms END) AS rooms_med,
        MODE(age_band) AS modal_age_band,
        AVG(CASE WHEN tenure LIKE '%owner%' THEN 1.0 WHEN tenure LIKE '%rent%' THEN 0.0 END) AS pct_owner,
        AVG(CASE WHEN tenure LIKE '%private%' THEN 1.0 WHEN tenure LIKE '%owner%' OR tenure LIKE '%social%' THEN 0.0 END) AS pct_priv_rent,
        AVG(CASE WHEN tenure LIKE '%social%' THEN 1.0 WHEN tenure LIKE '%owner%' OR tenure LIKE '%private%' THEN 0.0 END) AS pct_soc_rent,
        MEDIAN(CASE WHEN sap BETWEEN 1 AND 120 THEN sap END) AS sap_med
    """

    query = f"""
    COPY (
        WITH spine AS (
            SELECT postcode, postcode_sector, postcode_district
            FROM read_parquet('{onspd_path.as_posix()}')
        ),
        districts AS (
            SELECT DISTINCT postcode_district FROM spine
        ),
        raw AS (
            {raw_union_sql}
        ),
        dedup AS (
            SELECT *
            FROM raw
            QUALIFY ROW_NUMBER() OVER (PARTITION BY prop_key ORDER BY lodgement_dt DESC) = 1
        ),
        by_pc AS (
            SELECT postcode, {agg_cols} FROM dedup GROUP BY postcode
        ),
        by_sec AS (
            SELECT postcode_sector, {agg_cols} FROM dedup GROUP BY postcode_sector
        ),
        by_dist AS (
            SELECT postcode_district, {agg_cols} FROM dedup GROUP BY postcode_district
        ),
        base AS (
            SELECT
                s.postcode,
                COALESCE(p.certs, 0)::INTEGER AS epc_certs_count,
                CASE
                    WHEN COALESCE(p.certs, 0) >= {min_certs} THEN 'postcode'
                    WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN 'sector'
                    WHEN COALESCE(d.certs, 0) > 0 THEN 'district'
                    ELSE 'none'
                END AS epc_fallback_level,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_house WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_house ELSE d.pct_house END, 3) AS epc_pct_house,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_bungalow WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_bungalow ELSE d.pct_bungalow END, 3) AS epc_pct_bungalow,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_flat WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_flat ELSE d.pct_flat END, 3) AS epc_pct_flat,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_maisonette WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_maisonette ELSE d.pct_maisonette END, 3) AS epc_pct_maisonette,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_detached WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_detached ELSE d.pct_detached END, 3) AS epc_pct_detached,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_semi WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_semi ELSE d.pct_semi END, 3) AS epc_pct_semi,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_terraced WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_terraced ELSE d.pct_terraced END, 3) AS epc_pct_terraced,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.floor_area_med WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.floor_area_med ELSE d.floor_area_med END, 1) AS epc_floor_area_median_sqm,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.floor_area_iqr WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.floor_area_iqr ELSE d.floor_area_iqr END, 1) AS epc_floor_area_iqr_sqm,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.rooms_med WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.rooms_med ELSE d.rooms_med END, 1) AS epc_habitable_rooms_median,
                COALESCE(
                    CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.modal_age_band END,
                    CASE WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.modal_age_band END,
                    d.modal_age_band
                ) AS epc_modal_age_band,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_owner WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_owner ELSE d.pct_owner END, 3) AS epc_pct_owner_occupied,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_priv_rent WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_priv_rent ELSE d.pct_priv_rent END, 3) AS epc_pct_private_rented,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.pct_soc_rent WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.pct_soc_rent ELSE d.pct_soc_rent END, 3) AS epc_pct_social_rented,
                ROUND(CASE WHEN COALESCE(p.certs, 0) >= {min_certs} THEN p.sap_med WHEN COALESCE(sec.certs, 0) >= {min_certs} THEN sec.sap_med ELSE d.sap_med END, 1) AS epc_sap_score_median
            FROM spine s
            LEFT JOIN by_pc p ON s.postcode = p.postcode
            LEFT JOIN by_sec sec ON s.postcode_sector = sec.postcode_sector
            LEFT JOIN by_dist d ON s.postcode_district = d.postcode_district
        )
        SELECT
            base.*,
            {price_sqm_expr}
        FROM base
        {ppd_join_sql}
        ORDER BY base.postcode
    ) TO '{silver_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    tmp_dir = cfg.bronze_dir / "epc" / "_duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.execute(f"SET temp_directory='{tmp_dir.as_posix()}';")
        con.execute("SET preserve_insertion_order=false;")
        con.execute(query)
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{silver_path.as_posix()}')").fetchall()[0][0]
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    console.print(
        f"[green]Built Silver EPC features:[/green] {silver_path} "
        f"([bold]{row_count:,}[/bold] postcodes × 18 features)"
    )
    return silver_path


def run_epc(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    ew_source_path = download_epc(cfg, manifest, force=force)
    scot_source_path = download_scotland_epc(cfg, manifest, force=force)
    return build_epc_silver(cfg, ew_source_path, scot_source_path=scot_source_path)
