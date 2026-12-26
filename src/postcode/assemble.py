"""Assemble all Silver feature tables onto the ONSPD spine into a validated, versioned Gold dataset."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from rich.console import Console

from postcode.config import PROJECT_ROOT, PipelineConfig
from postcode.manifest import Manifest
from postcode.validate import print_validation_report, validate_gold_table

console = Console()

# Ordered list of Silver feature tables to left-join onto the ONSPD spine
SILVER_FEATURE_TABLES = [
    "geo",
    "osm",
    "ppd",
    "epc",
    "overture",
    "terrain",
    "stats19",
    "police",
    "aadf",
    "flood",
    "census",
    "schools",
]


def _git_provenance() -> dict[str, Any]:
    """Capture current Git commit SHA and dirty state for pricing auditability."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def assemble_gold(
    cfg: PipelineConfig,
    manifest: Manifest,
    export_csv: bool = False,
    skip_validation: bool = False,
) -> Path:
    """Left-join all available Silver tables onto ONSPD, validate staging, and promote to Gold."""
    cfg.ensure_dirs()
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine missing at {onspd_path}. Run `postcode update onspd` first.")

    joins: list[str] = []
    included_sources = ["onspd"]
    for name in SILVER_FEATURE_TABLES:
        path = cfg.silver_dir / f"{name}.parquet"
        if path.exists():
            joins.append(f"LEFT JOIN read_parquet('{path.as_posix()}') AS {name} USING (postcode)")
            included_sources.append(name)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    scope_slug = (cfg.postcode_prefix or "uk").lower()
    staging_path = cfg.gold_dir / "postcodes_staging.parquet"
    versioned_path = cfg.gold_dir / f"postcodes_{scope_slug}_{stamp}.parquet"
    latest_path = cfg.gold_dir / "postcodes_latest.parquet"

    select_sql = f"""
    SELECT *
    FROM read_parquet('{onspd_path.as_posix()}') AS onspd
    {' '.join(joins)}
    ORDER BY postcode
    """

    con = duckdb.connect()
    try:
        con.execute(f"COPY ({select_sql}) TO '{staging_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{staging_path.as_posix()}')").fetchall()[0][0]
        col_count = len(con.sql(f"DESCRIBE SELECT * FROM read_parquet('{staging_path.as_posix()}')").fetchall())
    finally:
        con.close()

    # Validate staging BEFORE promoting to latest/versioned Gold
    val_report = validate_gold_table(staging_path)
    print_validation_report(val_report)
    if not skip_validation and not val_report.passed:
        raise RuntimeError(
            f"Gold validation FAILED ({len(val_report.failures)} checks failed). "
            f"Staging file kept at {staging_path}; postcodes_latest.parquet was NOT overwritten."
        )

    shutil.copy2(staging_path, versioned_path)
    staging_path.replace(latest_path)

    if export_csv:
        csv_path = cfg.gold_dir / "postcodes_latest.csv"
        con = duckdb.connect()
        try:
            con.execute(
                f"COPY (SELECT * FROM read_parquet('{latest_path.as_posix()}')) "
                f"TO '{csv_path.as_posix()}' (FORMAT CSV, HEADER true);"
            )
        finally:
            con.close()
        console.print(f"[green]Exported Gold CSV:[/green] {csv_path}")

    cfg_dict = asdict(cfg)
    for k in ("bronze_dir", "silver_dir", "gold_dir"):
        p = Path(cfg_dict[k])
        try:
            cfg_dict[k] = p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            cfg_dict[k] = p.name

    meta_path = cfg.gold_dir / f"postcodes_{scope_slug}_{stamp}.metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "git": _git_provenance(),
                "scope_postcode_prefix": cfg.postcode_prefix,
                "row_count": row_count,
                "column_count": col_count,
                "included_silver_tables": included_sources,
                "validation": val_report.to_dict(),
                "config": cfg_dict,
                "bronze_manifest": manifest.all_sources(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    console.print(
        f"[green]Promoted Gold dataset:[/green] {latest_path} "
        f"([bold]{row_count:,}[/bold] rows × [bold]{col_count}[/bold] columns; sources={', '.join(included_sources)})"
    )
    return latest_path
