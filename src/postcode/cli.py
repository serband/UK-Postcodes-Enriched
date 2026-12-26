"""Command-line interface for the UK Postcode feature pipeline."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import click
import duckdb
from rich.console import Console
from rich.table import Table

from postcode.assemble import assemble_gold
from postcode.config import PROJECT_ROOT, load_config
from postcode.dictionary import generate_data_dictionary
from postcode.manifest import Manifest
from postcode.sources.aadf import run_aadf
from postcode.sources.census import run_census
from postcode.sources.epc import MissingEpcTokenError, run_epc
from postcode.sources.flood import run_flood
from postcode.sources.geo import run_geo
from postcode.sources.onspd import run_onspd
from postcode.sources.osm import run_osm
from postcode.sources.overture import run_overture
from postcode.sources.police import run_police
from postcode.sources.ppd import run_ppd
from postcode.sources.schools import run_schools
from postcode.sources.stats19 import run_stats19
from postcode.sources.terrain import run_terrain
from postcode.validate import print_validation_report, validate_gold_table

console = Console()

SOURCE_RUNNERS = [
    ("onspd", run_onspd),
    ("geo", run_geo),
    ("osm", run_osm),
    ("ppd", run_ppd),
    ("epc", run_epc),
    ("overture", run_overture),
    ("terrain", run_terrain),
    ("stats19", run_stats19),
    ("police", run_police),
    ("aadf", run_aadf),
    ("flood", run_flood),
    ("census", run_census),
    ("schools", run_schools),
]


@click.group()
def main() -> None:
    """UK Postcode Motor Pricing Feature Pipeline."""


@main.command()
@click.argument(
    "source",
    default="all",
    type=click.Choice(["all", "onspd", "geo", "osm", "ppd", "epc", "overture", "terrain", "stats19", "police", "aadf", "flood", "census", "schools"]),
)
@click.option("--force", is_flag=True, help="Force re-download even if manifest is up to date.")
@click.option("--rebuild-only", is_flag=True, help="Rebuild Gold & Docs from existing Silver tables without network calls.")
@click.option("--continue-on-error", is_flag=True, help="Continue updating remaining sources if one upstream fails.")
@click.option("--csv", "export_csv", is_flag=True, help="Also export Gold table as CSV.")
def update(
    source: str,
    force: bool,
    rebuild_only: bool,
    continue_on_error: bool,
    export_csv: bool,
) -> None:
    """Check upstream releases, download if newer, rebuild Silver tables, validate, and assemble Gold."""
    cfg = load_config()
    cfg.ensure_dirs()
    manifest = Manifest(cfg.bronze_dir)

    console.print(
        f"[bold]Scope:[/bold] postcode_prefix={cfg.postcode_prefix or 'ALL UK'}, "
        f"active_only={cfg.active_only}, rebuild_only={rebuild_only}"
    )

    if not rebuild_only:
        for name, runner in SOURCE_RUNNERS:
            if source not in ("all", name):
                continue
            try:
                runner(cfg, manifest, force=force)
            except MissingEpcTokenError as exc:
                if source == "all":
                    console.print(f"[yellow]Skipping EPC:[/yellow] set EPC_API_TOKEN in .env to enable ({exc})")
                else:
                    raise
            except Exception as exc:
                if continue_on_error:
                    console.print(f"[bold red]Source '{name}' failed (continuing):[/bold red] {exc}")
                else:
                    raise

    assemble_gold(cfg, manifest, export_csv=export_csv)
    generate_data_dictionary(cfg, manifest)


@main.command()
def validate() -> None:
    """Run automated QA validation checks on the latest Gold Parquet table."""
    cfg = load_config()
    gold_path = cfg.gold_dir / "postcodes_latest.parquet"
    if not gold_path.exists():
        console.print(f"[red]{gold_path} not found. Run `postcode update` first.[/red]")
        raise SystemExit(1)

    report = validate_gold_table(gold_path)
    print_validation_report(report)
    if not report.passed:
        raise SystemExit(1)


@main.command()
@click.option("--sample", default="SW1A 1AA", show_default=True, help="Sample postcode to display in the dictionary.")
def docs(sample: str) -> None:
    """Regenerate the interactive HTML data dictionary from the latest Gold table."""
    cfg = load_config()
    manifest = Manifest(cfg.bronze_dir)
    generate_data_dictionary(cfg, manifest, sample_postcode=sample)


@main.command()
def status() -> None:
    """Show tracked upstream source versions from the manifest."""
    cfg = load_config()
    manifest = Manifest(cfg.bronze_dir)
    sources = manifest.all_sources()

    if not sources:
        console.print("[yellow]No sources downloaded yet. Run `postcode update` first.[/yellow]")
        return

    table = Table(title="Bronze Source Manifest")
    table.add_column("Source", style="cyan")
    table.add_column("Title / Release")
    table.add_column("Version ID")
    table.add_column("Updated At (UTC)")
    for name, meta in sources.items():
        table.add_row(
            name,
            str(meta.get("title", "")),
            str(meta.get("version_id", "")),
            str(meta.get("updated_at", "")),
        )
    console.print(table)


@main.command()
@click.option(
    "--layer",
    default="gold",
    type=click.Choice(["onspd", "geo", "osm", "ppd", "epc", "overture", "terrain", "stats19", "police", "aadf", "flood", "census", "schools", "gold"]),
    show_default=True,
)
@click.option("--limit", default=10, show_default=True, help="Number of sample rows to display.")
def inspect(layer: str, limit: int) -> None:
    """Inspect summary stats and sample rows from a Silver or Gold Parquet table."""
    cfg = load_config()
    target = (
        cfg.gold_dir / "postcodes_latest.parquet"
        if layer == "gold"
        else cfg.silver_dir / f"{layer}.parquet"
    )
    if not target.exists():
        console.print(f"[red]{target} not found. Run `postcode update` first.[/red]")
        raise SystemExit(1)

    con = duckdb.connect()
    try:
        cols = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{target.as_posix()}')").fetchall()]
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{target.as_posix()}')").fetchall()[0][0]
        console.print(f"[bold]{target.name}:[/bold] {row_count:,} rows × {len(cols)} columns")

        sample_cols = cols[:10]
        rows = con.sql(
            f"SELECT {', '.join(sample_cols)} FROM read_parquet('{target.as_posix()}') LIMIT {int(limit)}"
        ).fetchall()
    finally:
        con.close()

    table = Table(title=f"Sample rows from {target.name}")
    for col in sample_cols:
        table.add_column(col)
    for r in rows:
        table.add_row(*["" if v is None else str(v) for v in r])
    console.print(table)


@main.command()
@click.option("--tag", default=None, help="Release tag (defaults to vYYYY.MM in UTC).")
@click.option("--title", default=None, help="Release title.")
@click.option("--clobber", is_flag=True, help="Overwrite assets if the release tag already exists.")
def publish(tag: str | None, title: str | None, clobber: bool) -> None:
    """Publish the latest versioned Gold Parquet, metadata JSON, and HTML dictionary to a private GitHub Release."""
    cfg = load_config()
    if not cfg.gold_dir.exists():
        console.print(f"[red]{cfg.gold_dir} not found. Run `postcode update` first.[/red]")
        raise SystemExit(1)

    versioned = sorted(
        (
            p
            for p in cfg.gold_dir.glob("postcodes_*.parquet")
            if p.name not in {"postcodes_latest.parquet", "postcodes_staging.parquet"}
        ),
        key=lambda p: p.stat().st_mtime,
    )
    parquet_path = versioned[-1] if versioned else (cfg.gold_dir / "postcodes_latest.parquet")
    if not parquet_path.exists():
        console.print("[red]No Gold Parquet file found to publish. Run `postcode update` first.[/red]")
        raise SystemExit(1)

    assets: list[Path] = [parquet_path]
    meta_path = parquet_path.with_suffix(".metadata.json")
    row_count = col_count = None
    sources_str = ""
    if meta_path.exists():
        assets.append(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        row_count = meta.get("row_count")
        col_count = meta.get("column_count")
        sources_list = meta.get("included_silver_tables", [])
        if sources_list:
            sources_str = ", ".join(sources_list)

    if row_count is None or col_count is None:
        con = duckdb.connect()
        try:
            row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')").fetchall()[0][0]
            col_count = len(con.sql(f"DESCRIBE SELECT * FROM read_parquet('{parquet_path.as_posix()}')").fetchall())
        finally:
            con.close()

    dict_path = PROJECT_ROOT / "docs" / "data_dictionary.html"
    if dict_path.exists():
        assets.append(dict_path)

    rel_tag = tag or datetime.now(timezone.utc).strftime("v%Y.%m")
    rel_title = title or f"UK Postcodes Enriched — {rel_tag} ({row_count:,} postcodes × {col_count} columns)"
    notes_parts = [f"Validated Gold dataset: **{row_count:,} postcodes × {col_count} columns** (`{parquet_path.name}`)."]
    if sources_str:
        notes_parts.append(f"Included sources: `{sources_str}`.")
    notes = "\n\n".join(notes_parts)

    # Check if tag already exists on GitHub
    check = subprocess.run(
        ["gh", "release", "view", rel_tag],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        if not clobber:
            console.print(
                f"[red]Release '{rel_tag}' already exists.[/red] Use `--tag` for a new version or `--clobber` to replace assets."
            )
            raise SystemExit(1)
        cmd = ["gh", "release", "upload", rel_tag, *[str(a) for a in assets], "--clobber"]
        console.print(f"[cyan]Updating assets on existing GitHub Release[/cyan] [bold]{rel_tag}[/bold]...")
    else:
        cmd = [
            "gh",
            "release",
            "create",
            rel_tag,
            *[str(a) for a in assets],
            "--title",
            rel_title,
            "--notes",
            notes,
        ]
        console.print(f"[cyan]Creating private GitHub Release[/cyan] [bold]{rel_tag}[/bold]...")

    res = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    console.print(f"[green]Published release:[/green] {rel_tag} ({len(assets)} assets)")
