"""HM Land Registry Price Paid Data (PPD) downloader and Silver feature builder."""

from __future__ import annotations

import csv
import re
import zipfile
from datetime import datetime, timezone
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

PPD_YEAR_URL = "http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/pp-{year}.csv"

console = Console()


def download_ppd_years(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> list[Path]:
    """Download rolling N years of HM Land Registry PPD CSVs if newer than manifest."""
    cfg.ensure_dirs()
    ppd_dir = cfg.bronze_dir / "ppd"
    ppd_dir.mkdir(parents=True, exist_ok=True)

    current_year = datetime.now(timezone.utc).year
    years = list(range(current_year - cfg.ppd_rolling_years + 1, current_year + 1))

    csv_paths: list[Path] = []
    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for year in years:
            url = PPD_YEAR_URL.format(year=year)
            csv_path = ppd_dir / f"pp-{year}.csv"
            source_key = f"ppd:{year}"

            head = client.head(url)
            if head.status_code == 404:
                console.print(f"[yellow]PPD {year} not yet published (404), skipping.[/yellow]")
                continue
            head.raise_for_status()

            version_id = (head.headers.get("etag") or head.headers.get("last-modified") or "").strip('"')
            last_modified = head.headers.get("last-modified", "")

            if not force and version_id and manifest.is_up_to_date(source_key, version_id, csv_path):
                console.print(f"[green]PPD {year} already up to date[/green] ({last_modified})")
                csv_paths.append(csv_path)
                continue

            console.print(f"[cyan]Downloading HM Land Registry PPD {year}...[/cyan]")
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
                version_id=version_id or last_modified,
                metadata={
                    "title": f"HM Land Registry Price Paid ({year})",
                    "year": year,
                    "last_modified": last_modified,
                    "download_url": url,
                    "file": str(csv_path.relative_to(cfg.bronze_dir)),
                    "size_bytes": csv_path.stat().st_size,
                },
            )
            console.print(f"[green]Saved PPD {year}:[/green] {csv_path}")
            csv_paths.append(csv_path)

    if not csv_paths:
        raise RuntimeError("No HM Land Registry PPD CSVs were downloaded.")
    return csv_paths


def _load_context_postcodes(
    cfg: PipelineConfig,
    min_e: float,
    max_e: float,
    min_n: float,
    max_n: float,
) -> pl.DataFrame:
    """Load all active postcodes (with easting, northing, imd_rank) within the padded BNG bbox.

    When scoped to a pilot district (e.g. SW1A), this reads nearby postcodes from the Bronze ONSPD
    archive so 3 km surrounding-area calculations don't suffer from edge clipping.
    """
    onspd_silver = cfg.silver_dir / "onspd.parquet"
    if not cfg.postcode_prefix:
        s_cols = pl.read_parquet_schema(onspd_silver).names()
        load = ["postcode", "easting", "northing", "imd_rank"] + (["country_code"] if "country_code" in s_cols else [])
        ctx = pl.read_parquet(onspd_silver, columns=load)
        if "country_code" not in ctx.columns:
            ctx = ctx.with_columns(pl.lit("E92000001").alias("country_code"))
        return ctx

    # Look for the cached ONSPD ZIP to extract the full UK CSV (or reuse if already extracted)
    onspd_bronze = cfg.bronze_dir / "onspd"
    zips = sorted(onspd_bronze.glob("*.zip"))
    if not zips:
        s_cols = pl.read_parquet_schema(onspd_silver).names()
        load = ["postcode", "easting", "northing", "imd_rank"] + (["country_code"] if "country_code" in s_cols else [])
        ctx = pl.read_parquet(onspd_silver, columns=load)
        if "country_code" not in ctx.columns:
            ctx = ctx.with_columns(pl.lit("E92000001").alias("country_code"))
        return ctx

    # Check if we already extracted the area CSVs covering our bbox; using the main CSV is fast in DuckDB
    # To stay fast during pilot runs, extract only the area multi_csvs whose prefix is in CR/RH/TN/SM/KT/SE/BR
    # or fall back to the main UK CSV if not found.
    extract_dir = onspd_bronze / "extracted"
    with zipfile.ZipFile(zips[-1], "r") as zf:
        names = zf.namelist()
        main_csvs = [n for n in names if re.search(r"(^|/)Data/ONSPD_.*_UK\.csv$", n, re.IGNORECASE)]
        if main_csvs:
            target_member = main_csvs[0]
            extracted_path = extract_dir / target_member
            if not extracted_path.exists():
                console.print(f"[cyan]Extracting full ONSPD lookup for 3 km context ring...[/cyan]")
                zf.extract(target_member, path=extract_dir)
        else:
            return pl.read_parquet(onspd_silver, columns=["postcode", "easting", "northing", "imd_rank"])

    with extracted_path.open("r", encoding="utf-8-sig", newline="") as f:
        header = {c.strip() for c in next(csv.reader(f))}

    def pick(cands: list[str], regex: str | None = None) -> str | None:
        for c in cands:
            if c in header:
                return c
        if regex:
            m = sorted(c for c in header if re.fullmatch(regex, c))
            if m:
                return m[-1]
        return None

    c_pcd = pick(["pcds", "pcd8", "pcd7"])
    c_term = pick(["doterm"])
    c_e = pick(["east1m", "oseast1m"])
    c_n = pick(["north1m", "osnrth1m"])
    c_imd = pick(["imd25ind", "imd20ind", "imd"], regex=r"imd\d{2}ind")
    c_ctry = pick(["ctry"], regex=r"ctry\d{2}cd")
    if not (c_pcd and c_e and c_n):
        return pl.read_parquet(onspd_silver, columns=["postcode", "easting", "northing", "imd_rank"]).with_columns(
            pl.lit("E92000001").alias("country_code")
        )

    imd_expr = f"CASE WHEN TRY_CAST(NULLIF(TRIM(\"{c_imd}\"), '') AS INTEGER) > 0 THEN TRY_CAST(NULLIF(TRIM(\"{c_imd}\"), '') AS INTEGER) ELSE NULL END" if c_imd else "NULL::INTEGER"
    ctry_expr = f"NULLIF(TRIM(\"{c_ctry}\"), '')" if c_ctry else "'E92000001'::VARCHAR"
    term_clause = f'AND NULLIF(TRIM("{c_term}"), \'\') IS NULL' if c_term else ""

    con = duckdb.connect()
    try:
        ctx = pl.from_arrow(
            con.sql(
                f"""
                SELECT
                    UPPER(REGEXP_REPLACE(TRIM("{c_pcd}"), '\\s+', ' ')) AS postcode,
                    TRY_CAST("{c_e}" AS DOUBLE) AS easting,
                    TRY_CAST("{c_n}" AS DOUBLE) AS northing,
                    {imd_expr} AS imd_rank,
                    {ctry_expr} AS country_code
                FROM read_csv_auto('{extracted_path.as_posix()}', all_varchar=true, header=true)
                WHERE TRY_CAST("{c_e}" AS DOUBLE) BETWEEN {min_e} AND {max_e}
                  AND TRY_CAST("{c_n}" AS DOUBLE) BETWEEN {min_n} AND {max_n}
                  {term_clause}
                """
            ).to_arrow_table()
        )
    finally:
        con.close()
    return ctx


def build_ppd_silver(cfg: PipelineConfig, csv_paths: list[Path]) -> Path:
    """Aggregate HM Land Registry PPD into postcode-level + 3 km surrounding features."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    schema_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in schema_cols
    load_cols = ["postcode", "postcode_sector", "postcode_district", "easting", "northing", "imd_rank"]
    if has_country:
        load_cols.append("country_code")
    spine = pl.read_parquet(onspd_path, columns=load_cols).sort("postcode")
    if not has_country:
        spine = spine.with_columns(pl.lit("E92000001").alias("country_code"))

    eastings = spine["easting"].to_numpy()
    northings = spine["northing"].to_numpy()
    radius_m = float(cfg.buffers_m.get("driving_zone", 3000))

    min_e, max_e = float(eastings.min()) - radius_m - 500.0, float(eastings.max()) + radius_m + 500.0
    min_n, max_n = float(northings.min()) - radius_m - 500.0, float(northings.max()) + radius_m + 500.0

    # Restrict context postcodes to England & Wales (HM Land Registry PPD scope)
    ctx_postcodes = _load_context_postcodes(cfg, min_e, max_e, min_n, max_n).filter(
        pl.col("country_code").is_in(["E92000001", "W92000004"])
    )
    console.print(f"[cyan]Loaded {ctx_postcodes.height:,} E&W context postcodes for {int(radius_m)}m surrounding ring[/cyan]")

    csv_list_sql = ", ".join(f"'{p.as_posix()}'" for p in csv_paths)
    min_txns = cfg.ppd_min_txns

    con = duckdb.connect()
    try:
        con.register("spine_df", spine)
        con.register("ctx_df", ctx_postcodes)

        # Load and clean Category A residential transactions from all yearly CSVs
        con.execute(
            f"""
            CREATE TEMP TABLE ppd_raw AS
            SELECT
                TRY_CAST(column01 AS DOUBLE) AS price,
                TRY_CAST(LEFT(column02, 4) AS INTEGER) AS tx_year,
                UPPER(REGEXP_REPLACE(TRIM(column03), '\\s+', ' ')) AS postcode,
                UPPER(TRIM(column04)) AS prop_type,
                UPPER(TRIM(column05)) AS old_new,
                UPPER(TRIM(column06)) AS duration,
                UPPER(TRIM(column14)) AS ppd_cat
            FROM read_csv(
                [{csv_list_sql}],
                header=false,
                all_varchar=true,
                ignore_errors=true
            )
            WHERE UPPER(TRIM(column14)) = 'A'
              AND TRY_CAST(column01 AS DOUBLE) >= 10000
              AND NULLIF(TRIM(column03), '') IS NOT NULL
            """
        )

        # Keep only transactions matching our target districts OR our 3km context postcodes
        con.execute(
            """
            CREATE TEMP TABLE ppd_scoped AS
            SELECT
                r.price,
                r.tx_year,
                r.postcode,
                SPLIT_PART(r.postcode, ' ', 1) AS postcode_district,
                SPLIT_PART(r.postcode, ' ', 1) || ' ' || LEFT(SPLIT_PART(r.postcode, ' ', 2), 1) AS postcode_sector,
                r.prop_type,
                r.old_new,
                r.duration
            FROM ppd_raw r
            WHERE r.postcode IN (SELECT postcode FROM ctx_df)
               OR SPLIT_PART(r.postcode, ' ', 1) IN (SELECT DISTINCT postcode_district FROM spine_df)
            """
        )

        max_year = con.sql("SELECT MAX(tx_year) FROM ppd_scoped").fetchall()[0][0]
        split_year = (max_year - 2) if max_year else 2024

        # Hierarchical aggregations: unit postcode, sector, district
        agg_cols = f"""
            COUNT(*) AS txns,
            MEDIAN(price) AS med_price,
            AVG(price) AS mean_price,
            QUANTILE_CONT(price, 0.75) - QUANTILE_CONT(price, 0.25) AS iqr_price,
            AVG(CASE WHEN prop_type = 'D' THEN 1.0 ELSE 0.0 END) AS pct_detached,
            AVG(CASE WHEN prop_type = 'S' THEN 1.0 ELSE 0.0 END) AS pct_semi,
            AVG(CASE WHEN prop_type = 'T' THEN 1.0 ELSE 0.0 END) AS pct_terraced,
            AVG(CASE WHEN prop_type = 'F' THEN 1.0 ELSE 0.0 END) AS pct_flat,
            AVG(CASE WHEN old_new = 'Y' THEN 1.0 ELSE 0.0 END) AS pct_new_build,
            AVG(CASE WHEN duration = 'F' THEN 1.0 ELSE 0.0 END) AS pct_freehold,
            MEDIAN(CASE WHEN tx_year >= {split_year} THEN price END) AS recent_med,
            MEDIAN(CASE WHEN tx_year < {split_year} THEN price END) AS prior_med
        """

        hier_df = pl.from_arrow(
            con.sql(
                f"""
            WITH by_pc AS (
                SELECT postcode, {agg_cols} FROM ppd_scoped GROUP BY postcode
            ),
            by_sec AS (
                SELECT postcode_sector, {agg_cols} FROM ppd_scoped GROUP BY postcode_sector
            ),
            by_dist AS (
                SELECT postcode_district, {agg_cols} FROM ppd_scoped GROUP BY postcode_district
            )
            SELECT
                s.postcode,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN COALESCE(p.txns, 0)::INTEGER ELSE NULL END AS ppd_txns_5y,
                CASE
                    WHEN s.country_code NOT IN ('E92000001', 'W92000004') THEN NULL
                    WHEN COALESCE(p.txns, 0) >= {min_txns} THEN 'postcode'
                    WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN 'sector'
                    WHEN COALESCE(d.txns, 0) > 0 THEN 'district'
                    ELSE 'none'
                END AS ppd_fallback_level,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE
                    WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.med_price
                    WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.med_price
                    ELSE d.med_price
                END, 0) ELSE NULL END AS ppd_median_price,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE
                    WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.mean_price
                    WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.mean_price
                    ELSE d.mean_price
                END, 0) ELSE NULL END AS ppd_mean_price,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE
                    WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.iqr_price
                    WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.iqr_price
                    ELSE d.iqr_price
                END, 0) ELSE NULL END AS ppd_price_iqr,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE
                    WHEN sec.prior_med > 0 AND sec.recent_med > 0
                        THEN 100.0 * (sec.recent_med - sec.prior_med) / sec.prior_med
                    WHEN d.prior_med > 0 AND d.recent_med > 0
                        THEN 100.0 * (d.recent_med - d.prior_med) / d.prior_med
                    ELSE NULL
                END, 1) ELSE NULL END AS ppd_price_growth_pct,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_detached WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_detached ELSE d.pct_detached END, 3) ELSE NULL END AS ppd_pct_detached,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_semi WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_semi ELSE d.pct_semi END, 3) ELSE NULL END AS ppd_pct_semi,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_terraced WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_terraced ELSE d.pct_terraced END, 3) ELSE NULL END AS ppd_pct_terraced,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_flat WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_flat ELSE d.pct_flat END, 3) ELSE NULL END AS ppd_pct_flat,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_new_build WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_new_build ELSE d.pct_new_build END, 3) ELSE NULL END AS ppd_pct_new_build,
                CASE WHEN s.country_code IN ('E92000001', 'W92000004') THEN ROUND(CASE WHEN COALESCE(p.txns, 0) >= {min_txns} THEN p.pct_freehold WHEN COALESCE(sec.txns, 0) >= {min_txns} THEN sec.pct_freehold ELSE d.pct_freehold END, 3) ELSE NULL END AS ppd_pct_freehold
            FROM spine_df s
            LEFT JOIN by_pc p ON s.postcode = p.postcode
            LEFT JOIN by_sec sec ON s.postcode_sector = sec.postcode_sector
            LEFT JOIN by_dist d ON s.postcode_district = d.postcode_district
            ORDER BY s.postcode
            """
            ).to_arrow_table()
        )

        # Context postcode median prices for 3 km surrounding fleet-value & wealth-contrast ring
        ctx_prices = pl.from_arrow(
            con.sql(
                """
            SELECT
                c.postcode,
                c.country_code,
                c.easting,
                c.northing,
                c.imd_rank,
                MEDIAN(p.price) AS pc_med_price,
                COUNT(p.price) AS pc_txns
            FROM ctx_df c
            LEFT JOIN ppd_scoped p ON c.postcode = p.postcode
            GROUP BY c.postcode, c.country_code, c.easting, c.northing, c.imd_rank
            """
            ).to_arrow_table()
        )
    finally:
        con.close()

    # --- Spatial 3 km Surrounding Fleet Value & Wealth/Deprivation Contrast (cKDTree, 1.8M-scalable) ---
    n_pc = spine.height
    spine_ctry = spine["country_code"].to_numpy()
    is_ew = (spine["country_code"].is_in(["E92000001", "W92000004"])).fill_null(False).to_numpy()
    spine_imd_arr = spine["imd_rank"].to_numpy().astype(np.float64)
    spine_med_price = hier_df["ppd_median_price"].to_numpy().astype(np.float64)

    surr_med = np.full(n_pc, np.nan, dtype=np.float64)
    surr_p25 = np.full(n_pc, np.nan, dtype=np.float64)
    price_ratio = np.full(n_pc, np.nan, dtype=np.float64)
    imd_min_3km = np.full(n_pc, np.nan, dtype=np.float64)
    imd_contrast = np.full(n_pc, np.nan, dtype=np.float64)

    use_grid = ctx_prices.height > 20_000
    if use_grid:
        console.print("[cyan]Using 250m BNG spatial grid for 3 km surrounding ring (full-UK mode)...[/cyan]")
        grid_ctx = (
            ctx_prices.with_columns(
                (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                (pl.col("northing") // 250 * 250 + 125).alias("gn"),
            )
            .group_by(["ge", "gn"])
            .agg(
                pl.col("pc_med_price").median().alias("cell_med_price"),
            )
        )
        ref_xy = np.column_stack((grid_ctx["ge"].to_numpy(), grid_ctx["gn"].to_numpy()))
        ref_price = grid_ctx["cell_med_price"].to_numpy().astype(np.float64)
        tree = cKDTree(ref_xy)

        ew_spine = spine.filter(pl.col("country_code").is_in(["E92000001", "W92000004"]))
        target_cells = (
            ew_spine.select(
                (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                (pl.col("northing") // 250 * 250 + 125).alias("gn"),
            )
            .unique()
        )
        t_xy = np.column_stack((target_cells["ge"].to_numpy(), target_cells["gn"].to_numpy()))
        n_cells = len(t_xy)
        c_med = np.full(n_cells, np.nan, dtype=np.float64)
        c_p25 = np.full(n_cells, np.nan, dtype=np.float64)

        for start in range(0, n_cells, 25_000):
            end = min(start + 25_000, n_cells)
            nbrs = tree.query_ball_point(t_xy[start:end], r=radius_m, workers=-1)
            for off, idxs in enumerate(nbrs):
                if not idxs:
                    continue
                ci = start + off
                arr = np.asarray(idxs, dtype=np.int32)
                ps = ref_price[arr]
                vp = ps[~np.isnan(ps)]
                if len(vp):
                    c_med[ci] = round(float(np.median(vp)), 0)
                    c_p25[ci] = round(float(np.percentile(vp, 25)), 0)

        cell_res = pl.DataFrame({"ge": target_cells["ge"], "gn": target_cells["gn"], "s_med": c_med, "s_p25": c_p25})
        joined = (
            spine.select(
                (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                (pl.col("northing") // 250 * 250 + 125).alias("gn"),
            )
            .join(cell_res, on=["ge", "gn"], how="left")
        )
        surr_med = np.where(is_ew, joined["s_med"].to_numpy(), np.nan)
        surr_p25 = np.where(is_ew, joined["s_p25"].to_numpy(), np.nan)

        # Within-country IMD 3 km minimum (so Wales 1..1,917 never mixes with England 1..33,755)
        for ctry_code in ("E92000001", "W92000004"):
            c_ctx = ctx_prices.filter((pl.col("country_code") == ctry_code) & pl.col("imd_rank").is_not_null())
            c_idx = np.flatnonzero(spine_ctry == ctry_code)
            if c_ctx.height == 0 or len(c_idx) == 0:
                continue
            g_imd = (
                c_ctx.with_columns(
                    (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                    (pl.col("northing") // 250 * 250 + 125).alias("gn"),
                )
                .group_by(["ge", "gn"])
                .agg(pl.col("imd_rank").min().alias("cell_min_imd"))
            )
            i_xy = np.column_stack((g_imd["ge"].to_numpy(), g_imd["gn"].to_numpy()))
            i_vals = g_imd["cell_min_imd"].to_numpy().astype(np.float64)
            i_tree = cKDTree(i_xy)

            sub_cells = (
                spine[c_idx.tolist()].select(
                    (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                    (pl.col("northing") // 250 * 250 + 125).alias("gn"),
                )
                .unique()
            )
            st_xy = np.column_stack((sub_cells["ge"].to_numpy(), sub_cells["gn"].to_numpy()))
            sc_min = np.full(len(st_xy), np.nan, dtype=np.float64)
            for start in range(0, len(st_xy), 25_000):
                end = min(start + 25_000, len(st_xy))
                nbrs = i_tree.query_ball_point(st_xy[start:end], r=radius_m, workers=-1)
                for off, idxs in enumerate(nbrs):
                    if idxs:
                        sc_min[start + off] = float(np.min(i_vals[np.asarray(idxs, dtype=np.int32)]))
            imd_cell_df = pl.DataFrame({"ge": sub_cells["ge"], "gn": sub_cells["gn"], "s_imd": sc_min})
            j_imd = (
                spine[c_idx.tolist()].select(
                    (pl.col("easting") // 250 * 250 + 125).alias("ge"),
                    (pl.col("northing") // 250 * 250 + 125).alias("gn"),
                )
                .join(imd_cell_df, on=["ge", "gn"], how="left")
            )
            imd_min_3km[c_idx] = j_imd["s_imd"].to_numpy()
    else:
        ew_idx = np.flatnonzero(is_ew)
        if ctx_prices.height > 0 and len(ew_idx) > 0:
            ctx_xy = np.column_stack((ctx_prices["easting"].to_numpy(), ctx_prices["northing"].to_numpy()))
            tree = cKDTree(ctx_xy)
            ctx_med_arr = ctx_prices["pc_med_price"].to_numpy().astype(np.float64)
            pc_xy = np.column_stack((eastings[ew_idx], northings[ew_idx]))
            nbrs = tree.query_ball_point(pc_xy, r=radius_m, workers=-1)
            for pos, idxs in enumerate(nbrs):
                if not idxs:
                    continue
                gi = ew_idx[pos]
                prices = ctx_med_arr[np.asarray(idxs, dtype=np.int32)]
                valid_p = prices[~np.isnan(prices)]
                if len(valid_p) > 0:
                    surr_med[gi] = round(float(np.median(valid_p)), 0)
                    surr_p25[gi] = round(float(np.percentile(valid_p, 25)), 0)

        # Within-country IMD 3 km minimum
        for ctry_code in ("E92000001", "W92000004"):
            c_ctx = ctx_prices.filter((pl.col("country_code") == ctry_code) & pl.col("imd_rank").is_not_null())
            c_idx = np.flatnonzero(spine_ctry == ctry_code)
            if c_ctx.height == 0 or len(c_idx) == 0:
                continue
            i_xy = np.column_stack((c_ctx["easting"].to_numpy(), c_ctx["northing"].to_numpy()))
            i_vals = c_ctx["imd_rank"].to_numpy().astype(np.float64)
            i_tree = cKDTree(i_xy)
            sub_xy = np.column_stack((eastings[c_idx], northings[c_idx]))
            nbrs = i_tree.query_ball_point(sub_xy, r=radius_m, workers=-1)
            for pos, idxs in enumerate(nbrs):
                if idxs:
                    imd_min_3km[c_idx[pos]] = float(np.min(i_vals[np.asarray(idxs, dtype=np.int32)]))

    valid_ratio = is_ew & (~np.isnan(spine_med_price)) & (~np.isnan(surr_med)) & (surr_med > 0)
    price_ratio[valid_ratio] = np.round(spine_med_price[valid_ratio] / surr_med[valid_ratio], 3)

    valid_imd_c = is_ew & (~np.isnan(spine_imd_arr)) & (spine_imd_arr > 0) & (~np.isnan(imd_min_3km))
    imd_contrast[valid_imd_c] = spine_imd_arr[valid_imd_c] - imd_min_3km[valid_imd_c]

    spatial_df = pl.DataFrame(
        {
            "ppd_surrounding_3km_median_price": surr_med,
            "ppd_surrounding_3km_p25_price": surr_p25,
            "ppd_price_ratio_vs_3km": price_ratio,
            "imd_min_rank_3km": imd_min_3km,
            "imd_contrast_vs_3km": imd_contrast,
        }
    ).with_columns(pl.selectors.float().fill_nan(None))

    out_df = pl.concat([hier_df, spatial_df], how="horizontal")
    silver_path = cfg.silver_dir / "ppd.parquet"
    out_df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver PPD features:[/green] {silver_path} "
        f"([bold]{out_df.height:,}[/bold] postcodes × [bold]{out_df.width - 1}[/bold] features)"
    )
    return silver_path


def run_ppd(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    csv_paths = download_ppd_years(cfg, manifest, force=force)
    return build_ppd_silver(cfg, csv_paths)
