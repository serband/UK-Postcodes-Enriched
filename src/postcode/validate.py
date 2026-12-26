"""Automated data-quality validation gate for Gold postcode rating tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console
from rich.table import Table

from postcode.dictionary import FIELD_REGISTRY

console = Console()


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


@dataclass
class ValidationReport:
    target: str
    row_count: int
    column_count: int
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "FAIL"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "WARN"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "passed": self.passed,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "failure_count": len(self.failures),
            "warning_count": len(self.warnings),
            "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in self.checks],
        }


def validate_gold_table(
    parquet_path: Path,
    max_model_null_pct: float = 20.0,
    warn_model_null_pct: float = 5.0,
) -> ValidationReport:
    """Run key integrity, coordinate bounds, value range, and null-rate checks on a Gold Parquet."""
    df = pl.read_parquet(parquet_path)
    report = ValidationReport(target=parquet_path.name, row_count=df.height, column_count=df.width)

    # 1. Non-empty dataset
    if df.height == 0:
        report.checks.append(CheckResult("row_count", "FAIL", "Dataset has 0 rows."))
        return report
    report.checks.append(CheckResult("row_count", "PASS", f"{df.height:,} postcodes × {df.width} columns"))

    # 2. Primary key integrity (postcode non-null and unique)
    if "postcode" not in df.columns:
        report.checks.append(CheckResult("primary_key", "FAIL", "Missing 'postcode' column."))
    else:
        null_pk = df["postcode"].null_count()
        dup_pk = df.height - df["postcode"].n_unique()
        if null_pk > 0 or dup_pk > 0:
            report.checks.append(CheckResult("primary_key", "FAIL", f"{null_pk} null, {dup_pk} duplicate postcodes."))
        else:
            report.checks.append(CheckResult("primary_key", "PASS", "All postcodes non-null and unique."))

    # 3. UK coordinate bounds (BNG & WGS84)
    if {"easting", "northing", "lat", "lon"}.issubset(df.columns):
        bad_coords = df.filter(
            (pl.col("easting") < 0)
            | (pl.col("easting") > 700_000)
            | (pl.col("northing") < 0)
            | (pl.col("northing") > 1_300_000)
            | (pl.col("lat") < 49.0)
            | (pl.col("lat") > 61.5)
            | (pl.col("lon") < -9.0)
            | (pl.col("lon") > 2.5)
        ).height
        status = "FAIL" if bad_coords > 0 else "PASS"
        report.checks.append(
            CheckResult("uk_coordinate_bounds", status, f"{bad_coords} rows outside UK BNG/WGS84 bounds.")
        )

    # 4. Non-negative distances
    dist_cols = [c for c in df.columns if "_dist_" in c]
    bad_dist: list[str] = []
    for c in dist_cols:
        neg = df.filter(pl.col(c) < 0).height
        if neg > 0:
            bad_dist.append(f"{c} ({neg})")
    report.checks.append(
        CheckResult(
            "non_negative_distances",
            "FAIL" if bad_dist else "PASS",
            f"Negative distances in: {', '.join(bad_dist)}" if bad_dist else f"All {len(dist_cols)} distance columns >= 0.",
        )
    )

    # 5. Share / proportion columns in [0, 1]
    share_cols = [
        c
        for c in df.columns
        if ("_pct_" in c or "coverage_ratio" in c)
        and not c.endswith("_growth_pct")
        and not c.endswith("_slope_pct")
    ]
    bad_shares: list[str] = []
    for c in share_cols:
        oob = df.filter((pl.col(c) < 0.0) | (pl.col(c) > 1.0)).height
        if oob > 0:
            bad_shares.append(f"{c} ({oob})")
    report.checks.append(
        CheckResult(
            "proportion_bounds_0_1",
            "FAIL" if bad_shares else "PASS",
            f"Out-of-bounds [0,1] values in: {', '.join(bad_shares)}"
            if bad_shares
            else f"All {len(share_cols)} share/coverage columns within [0, 1].",
        )
    )

    # 6. Property value sanity
    if "ppd_median_price" in df.columns:
        low_px = df.filter(pl.col("ppd_median_price") < 10_000).height
        report.checks.append(
            CheckResult(
                "ppd_price_sanity",
                "FAIL" if low_px > 0 else "PASS",
                f"{low_px} postcodes with median price < £10,000." if low_px else "All PPD median prices >= £10,000.",
            )
        )

    # 7. Null-rate guard on model-ready columns
    high_nulls: list[str] = []
    warn_nulls: list[str] = []
    for col in df.columns:
        meta = FIELD_REGISTRY.get(col)
        if meta and meta.role != "model":
            continue
        null_pct = 100.0 * df[col].null_count() / df.height
        if null_pct > max_model_null_pct:
            high_nulls.append(f"{col} ({null_pct:.1f}%)")
        elif null_pct > warn_model_null_pct:
            warn_nulls.append(f"{col} ({null_pct:.1f}%)")

    if high_nulls:
        report.checks.append(
            CheckResult("model_null_rates", "FAIL", f">{max_model_null_pct:.0f}% null: {', '.join(high_nulls)}")
        )
    elif warn_nulls:
        report.checks.append(
            CheckResult("model_null_rates", "WARN", f">{warn_model_null_pct:.0f}% null: {', '.join(warn_nulls)}")
        )
    else:
        report.checks.append(
            CheckResult("model_null_rates", "PASS", f"All model-ready columns <= {warn_model_null_pct:.0f}% null.")
        )

    return report


def print_validation_report(report: ValidationReport) -> None:
    table = Table(title=f"Validation Report — {report.target}")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")
    for c in report.checks:
        style = {"PASS": "green", "WARN": "yellow", "FAIL": "bold red"}[c.status]
        table.add_row(c.name, f"[{style}]{c.status}[/{style}]", c.detail)
    console.print(table)
