"""Overture Maps Buildings fetcher (single UK S3 scan -> 0.5° Hive cache + parallel adaptive BNG Silver tiles)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
import shutil
import time

import duckdb
import httpx
import numpy as np
import polars as pl
from pyproj import Transformer
from rich.console import Console
from shapely import Point, Polygon, STRtree, from_wkb

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

OVERTURE_STAC_URL = "https://stac.overturemaps.org/catalog.json"
OVERTURE_S3_GLOB = "s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*"

console = Console()


def discover_latest_overture_release() -> str:
    """Query Overture Maps STAC catalog for the latest release version."""
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(OVERTURE_STAC_URL)
        resp.raise_for_status()
        payload = resp.json()
    latest = payload.get("latest")
    if not latest:
        raise RuntimeError("Could not determine latest Overture Maps release from STAC catalog.")
    return str(latest)


def _stage_a_fetch_uk_partitioned(
    cfg: PipelineConfig,
    manifest: Manifest,
    release: str,
    onspd_path: Path,
    force: bool = False,
) -> Path:
    """Run ONE DuckDB S3 scan for the overall ONSPD bbox and write local 0.5° x 0.5° Hive-partitioned Parquet."""
    uk_dir = cfg.bronze_dir / "overture" / f"uk_{release}"
    done_marker = uk_dir / "_DONE"

    if not force and done_marker.exists():
        console.print(f"[green]Stage A — Overture local Hive cache already complete:[/green] {uk_dir}")
        return uk_dir

    if uk_dir.exists():
        shutil.rmtree(uk_dir)
    uk_dir.mkdir(parents=True, exist_ok=True)

    pad_deg = 0.02
    con_b = duckdb.connect()
    try:
        min_lon, max_lon, min_lat, max_lat = con_b.sql(
            f"""
            SELECT MIN(lon), MAX(lon), MIN(lat), MAX(lat)
            FROM read_parquet('{onspd_path.as_posix()}')
            """
        ).fetchall()[0]
    finally:
        con_b.close()

    min_lon = float(min_lon) - pad_deg
    max_lon = float(max_lon) + pad_deg
    min_lat = float(min_lat) - pad_deg
    max_lat = float(max_lat) + pad_deg

    s3_path = OVERTURE_S3_GLOB.format(release=release)
    console.print(
        f"[cyan]Stage A — Single Overture S3 scan ({release}) for bbox "
        f"lon [{min_lon:.3f}, {max_lon:.3f}], lat [{min_lat:.3f}, {max_lat:.3f}] -> 0.5° Hive cache...[/cyan]"
    )

    last_err: Exception | None = None
    for attempt in range(1, 4):
        con = duckdb.connect()
        try:
            con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
            con.execute("SET s3_region='us-west-2';")
            con.execute(
                f"""
                COPY (
                    SELECT
                        id,
                        class,
                        height,
                        bbox.xmin AS xmin,
                        bbox.xmax AS xmax,
                        bbox.ymin AS ymin,
                        bbox.ymax AS ymax,
                        CAST(FLOOR(bbox.xmin * 2) AS INTEGER) AS lon_bin,
                        CAST(FLOOR(bbox.ymin * 2) AS INTEGER) AS lat_bin,
                        ST_AsWKB(geometry) AS wkb
                    FROM read_parquet('{s3_path}', filename=false, hive_partitioning=true)
                    WHERE bbox.xmin <= {max_lon}
                      AND bbox.xmax >= {min_lon}
                      AND bbox.ymin <= {max_lat}
                      AND bbox.ymax >= {min_lat}
                ) TO '{uk_dir.as_posix()}' (
                    FORMAT PARQUET,
                    PARTITION_BY (lon_bin, lat_bin),
                    COMPRESSION ZSTD,
                    OVERWRITE_OR_IGNORE true
                );
                """
            )
            pq_files = list(uk_dir.rglob("*.parquet"))
            total_bytes = sum(p.stat().st_size for p in pq_files)
            done_marker.write_text(
                f"release={release}\nfiles={len(pq_files)}\nbytes={total_bytes}\n",
                encoding="utf-8",
            )
            console.print(
                f"[green]Stage A complete:[/green] {len(pq_files)} partition file(s) "
                f"({total_bytes / (1024**2):,.1f} MB) in {uk_dir}"
            )
            manifest.record(
                "overture_buildings_bronze",
                version_id=f"{release}:uk_hive",
                metadata={
                    "title": f"Overture Maps Buildings Bronze Cache ({release})",
                    "release": release,
                    "s3_source": s3_path,
                    "partition_files": len(pq_files),
                    "size_bytes": total_bytes,
                },
            )
            return uk_dir
        except Exception as exc:
            last_err = exc
            console.print(f"[yellow]Overture S3 scan attempt {attempt}/3 failed:[/yellow] {exc}")
            if uk_dir.exists():
                shutil.rmtree(uk_dir)
                uk_dir.mkdir(parents=True, exist_ok=True)
            if attempt < 3:
                time.sleep(3.0 * attempt)
        finally:
            con.close()

    assert last_err is not None
    raise last_err


def _side_of_line(line, pt: Point) -> int:
    proj = line.project(pt)
    p0 = line.interpolate(max(proj - 1.0, 0.0))
    p1 = line.interpolate(min(proj + 1.0, line.length))
    cross = (p1.x - p0.x) * (pt.y - p0.y) - (p1.y - p0.y) * (pt.x - p0.x)
    return 1 if cross >= 0 else -1


def _compute_overture_tile(
    sub_spine: pl.DataFrame,
    raw_bldgs: pl.DataFrame,
    road_lines: list,
) -> pl.DataFrame:
    """Compute all 16 Overture building features for a single tile of postcodes."""
    n_pc = sub_spine.height
    tx = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)

    # Always project postcode (lon, lat) -> EPSG:27700 so NI (Irish Grid easting/northing) aligns with polygons
    if "lon" in sub_spine.columns and "lat" in sub_spine.columns:
        pc_es, pc_ns = tx.transform(
            sub_spine["lon"].to_numpy().astype(np.float64),
            sub_spine["lat"].to_numpy().astype(np.float64),
        )
    else:
        pc_es = sub_spine["easting"].to_numpy().astype(np.float64)
        pc_ns = sub_spine["northing"].to_numpy().astype(np.float64)

    pc_pts = [Point(float(e), float(n)) for e, n in zip(pc_es, pc_ns)]

    cnt_100 = np.zeros(n_pc, dtype=np.int32)
    cnt_250 = np.zeros(n_pc, dtype=np.int32)
    area_med_100 = np.full(n_pc, np.nan, dtype=np.float64)
    area_p75_100 = np.full(n_pc, np.nan, dtype=np.float64)
    area_iqr_100 = np.full(n_pc, np.nan, dtype=np.float64)
    cov_100 = np.zeros(n_pc, dtype=np.float64)
    cov_250 = np.zeros(n_pc, dtype=np.float64)
    height_med_100 = np.full(n_pc, np.nan, dtype=np.float64)
    spacing_med_100 = np.full(n_pc, np.nan, dtype=np.float64)
    pct_touching_100 = np.full(n_pc, np.nan, dtype=np.float64)
    outbldg_100 = np.zeros(n_pc, dtype=np.int32)
    outbldg_250 = np.zeros(n_pc, dtype=np.int32)
    outbldg_ratio_100 = np.full(n_pc, np.nan, dtype=np.float64)
    setback_med_100 = np.full(n_pc, np.nan, dtype=np.float64)
    setback_min_100 = np.full(n_pc, np.nan, dtype=np.float64)
    canyon_width_m = np.full(n_pc, np.nan, dtype=np.float64)

    if raw_bldgs.height > 0:
        polys_bng: list[Polygon] = []
        areas: list[float] = []
        heights: list[float] = []
        is_garage_cls: list[bool] = []

        for wkb_bytes, b_cls, h_val in zip(
            raw_bldgs["wkb"].to_list(),
            raw_bldgs["class"].to_list(),
            raw_bldgs["height"].to_list(),
        ):
            if not wkb_bytes:
                continue
            geom = from_wkb(wkb_bytes)
            if geom.geom_type == "MultiPolygon":
                geom = max(geom.geoms, key=lambda g: g.area)
            if geom.geom_type != "Polygon" or geom.is_empty:
                continue
            lons, lats = geom.exterior.xy
            es, ns = tx.transform(list(lons), list(lats))
            p_bng = Polygon(list(zip(es, ns)))
            if not p_bng.is_valid:
                p_bng = p_bng.buffer(0)
            if p_bng.is_empty or p_bng.area < 4.0:
                continue
            polys_bng.append(p_bng)
            areas.append(float(p_bng.area))
            heights.append(float(h_val) if h_val is not None else np.nan)
            is_garage_cls.append((b_cls or "").lower() in {"garage", "garages", "carport", "shed"})

        n_bldg = len(polys_bng)
        if n_bldg > 0:
            areas_arr = np.array(areas, dtype=np.float64)
            heights_arr = np.array(heights, dtype=np.float64)
            outbldg_mask = np.array(is_garage_cls, dtype=bool) | ((areas_arr >= 12.0) & (areas_arr <= 40.0))
            main_bldg_mask = (~outbldg_mask) & (areas_arr >= 40.0)

            bldg_tree = STRtree(polys_bng)
            bldg_centroids = [p.centroid for p in polys_bng]

            # Building spacing (nearest-neighbour query on STRtree)
            spacing_arr = np.full(n_bldg, np.nan, dtype=np.float64)
            bldg_buf30 = [p.buffer(30.0) for p in polys_bng]
            idx_a, idx_b = bldg_tree.query(bldg_buf30, predicate="intersects")
            if len(idx_a):
                order = np.argsort(idx_a)
                idx_a_s, idx_b_s = idx_a[order], idx_b[order]
                splits = np.flatnonzero(np.diff(idx_a_s)) + 1
                for g_a, g_b in zip(np.split(idx_a_s, splits), np.split(idx_b_s, splits)):
                    a_i = int(g_a[0])
                    pa = polys_bng[a_i]
                    min_d = np.inf
                    for b_i in g_b:
                        b_i_int = int(b_i)
                        if b_i_int == a_i:
                            continue
                        d = pa.distance(polys_bng[b_i_int])
                        if d < min_d:
                            min_d = d
                            if d == 0.0:
                                break
                    if np.isfinite(min_d):
                        spacing_arr[a_i] = min_d

            road_tree = STRtree(road_lines) if road_lines else None
            bldg_setback_m = np.full(n_bldg, np.nan, dtype=np.float64)
            if road_tree is not None:
                bldg_nr = road_tree.nearest(bldg_centroids)
                for i in range(n_bldg):
                    d_sb = polys_bng[i].distance(road_lines[int(bldg_nr[i])])
                    if d_sb <= 200.0:
                        bldg_setback_m[i] = d_sb

            pc_nr = road_tree.nearest(pc_pts) if road_tree is not None else np.full(n_pc, -1, dtype=np.int32)

            buf_100 = [pt.buffer(100.0) for pt in pc_pts]
            buf_250 = [pt.buffer(250.0) for pt in pc_pts]
            area_100 = math.pi * (100.0**2)
            area_250 = math.pi * (250.0**2)

            idx_pc, idx_bl = bldg_tree.query(buf_100, predicate="intersects")
            if len(idx_pc):
                order = np.argsort(idx_pc)
                idx_pc_s, idx_bl_s = idx_pc[order], idx_bl[order]
                splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
                for g_pc, g_bl in zip(np.split(idx_pc_s, splits), np.split(idx_bl_s, splits)):
                    p_i = int(g_pc[0])
                    cnt_100[p_i] = len(g_bl)
                    cov_100[p_i] = min(float(np.sum(areas_arr[g_bl])) / area_100, 1.0)
                    out_cnt = int(np.sum(outbldg_mask[g_bl]))
                    outbldg_100[p_i] = out_cnt

                    main_idx = g_bl[main_bldg_mask[g_bl]]
                    use_idx = main_idx if len(main_idx) > 0 else g_bl
                    m_areas = areas_arr[use_idx]
                    area_med_100[p_i] = float(np.median(m_areas))
                    p25, p75 = np.percentile(m_areas, [25, 75])
                    area_p75_100[p_i] = float(p75)
                    area_iqr_100[p_i] = float(p75 - p25)

                    if len(main_idx) > 0:
                        outbldg_ratio_100[p_i] = out_cnt / len(main_idx)

                    h_vals = heights_arr[use_idx]
                    h_valid = h_vals[~np.isnan(h_vals)]
                    if len(h_valid) > 0:
                        height_med_100[p_i] = float(np.median(h_valid))

                    sp_vals = spacing_arr[use_idx]
                    sp_valid = sp_vals[~np.isnan(sp_vals)]
                    if len(sp_valid) > 0:
                        spacing_med_100[p_i] = float(np.median(sp_valid))
                        pct_touching_100[p_i] = float(np.mean(sp_valid <= 0.5))

                    sb_vals = bldg_setback_m[use_idx]
                    sb_valid = sb_vals[~np.isnan(sb_vals)]
                    if len(sb_valid) > 0:
                        setback_med_100[p_i] = float(np.median(sb_valid))
                        setback_min_100[p_i] = float(np.min(sb_valid))

                    if road_tree is not None and pc_nr[p_i] >= 0:
                        road_line = road_lines[int(pc_nr[p_i])]
                        left_d: list[float] = []
                        right_d: list[float] = []
                        for b_i in use_idx:
                            b_i_int = int(b_i)
                            d = polys_bng[b_i_int].distance(road_line)
                            if d <= 45.0:
                                if _side_of_line(road_line, bldg_centroids[b_i_int]) > 0:
                                    left_d.append(d)
                                else:
                                    right_d.append(d)
                        if left_d and right_d:
                            canyon_width_m[p_i] = float(np.median(left_d) + np.median(right_d))
                        elif left_d or right_d:
                            canyon_width_m[p_i] = float(2.0 * np.median(left_d or right_d))

            idx_pc2, idx_bl2 = bldg_tree.query(buf_250, predicate="intersects")
            if len(idx_pc2):
                cnt_250 = np.bincount(idx_pc2, minlength=n_pc).astype(np.int32)
                outbldg_250 = np.bincount(
                    idx_pc2, weights=outbldg_mask[idx_bl2].astype(np.int32), minlength=n_pc
                ).astype(np.int32)
                area_sums_250 = np.bincount(idx_pc2, weights=areas_arr[idx_bl2], minlength=n_pc)
                cov_250 = np.minimum(area_sums_250 / area_250, 1.0)

    return pl.DataFrame(
        {
            "postcode": sub_spine["postcode"],
            "ov_buildings_100m": cnt_100,
            "ov_buildings_250m": cnt_250,
            "ov_building_area_median_100m": np.round(area_med_100, 1),
            "ov_building_area_p75_100m": np.round(area_p75_100, 1),
            "ov_building_area_iqr_100m": np.round(area_iqr_100, 1),
            "ov_building_coverage_ratio_100m": np.round(cov_100, 3),
            "ov_building_coverage_ratio_250m": np.round(cov_250, 3),
            "ov_building_height_median_100m": np.round(height_med_100, 1),
            "ov_building_spacing_median_100m": np.round(spacing_med_100, 2),
            "ov_pct_touching_buildings_100m": np.round(pct_touching_100, 3),
            "ov_outbuildings_100m": outbldg_100,
            "ov_outbuildings_250m": outbldg_250,
            "ov_outbuilding_ratio_100m": np.round(outbldg_ratio_100, 3),
            "ov_road_setback_median_100m": np.round(setback_med_100, 1),
            "ov_road_setback_min_100m": np.round(setback_min_100, 1),
            "ov_street_canyon_width_m": np.round(canyon_width_m, 1),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))


def _process_single_overture_tile(args: tuple) -> tuple[str, int, int]:
    """Top-level Windows-safe worker for parallel adaptive BNG Overture building tile processing."""
    slug, e0, e1, n0, n1, onspd_pq, uk_dir_str, silver_tile_dir_str, bronze_root_str = args
    tile_silver = Path(silver_tile_dir_str) / f"{slug}.parquet"
    uk_dir = Path(uk_dir_str)

    con = duckdb.connect()
    try:
        sub = pl.from_arrow(
            con.sql(
                f"""
                SELECT postcode, easting, northing, lat, lon
                FROM read_parquet('{onspd_pq}')
                WHERE easting >= {e0} AND easting < {e1}
                  AND northing >= {n0} AND northing < {n1}
                """
            ).to_arrow_table()
        )
        if sub.height == 0:
            return slug, 0, 0

        pad_deg = 0.006  # ~400–650 m WGS84 pad around tile
        min_lon = float(sub["lon"].min()) - pad_deg
        max_lon = float(sub["lon"].max()) + pad_deg
        min_lat = float(sub["lat"].min()) - pad_deg
        max_lat = float(sub["lat"].max()) + pad_deg

        # Compute overlapping 0.5° Hive partition buckets (-1 handles buildings spanning a boundary)
        lb_min = math.floor(min_lon * 2.0) - 1
        lb_max = math.floor(max_lon * 2.0)
        ab_min = math.floor(min_lat * 2.0) - 1
        ab_max = math.floor(max_lat * 2.0)

        part_files: list[str] = []
        for lb in range(lb_min, lb_max + 1):
            for ab in range(ab_min, ab_max + 1):
                bdir = uk_dir / f"lon_bin={lb}" / f"lat_bin={ab}"
                if bdir.is_dir():
                    for pq in bdir.glob("*.parquet"):
                        part_files.append(pq.as_posix())

        if part_files:
            file_list_sql = ", ".join(f"'{f}'" for f in part_files)
            raw_bldgs = pl.from_arrow(
                con.sql(
                    f"""
                    SELECT DISTINCT id, class, height, wkb
                    FROM read_parquet([{file_list_sql}])
                    WHERE xmin <= {max_lon} AND xmax >= {min_lon}
                      AND ymin <= {max_lat} AND ymax >= {min_lat}
                    """
                ).to_arrow_table()
            )
        else:
            raw_bldgs = pl.DataFrame(
                schema={"id": pl.String, "class": pl.String, "height": pl.Float64, "wkb": pl.Binary}
            )

        # Load public roads from cached parsed OSM roads Parquet in BNG (using projected WGS84->BNG bounds)
        parsed_roads = Path(bronze_root_str) / "osm" / "parsed" / "roads.parquet"
        road_lines: list = []
        if parsed_roads.exists():
            pad_m = 400.0
            tx_r = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
            re_arr, rn_arr = tx_r.transform(
                sub["lon"].to_numpy().astype(np.float64),
                sub["lat"].to_numpy().astype(np.float64),
            )
            min_e = float(np.min(re_arr)) - pad_m
            max_e = float(np.max(re_arr)) + pad_m
            min_n = float(np.min(rn_arr)) - pad_m
            max_n = float(np.max(rn_arr)) + pad_m
            wkbs = con.sql(
                f"SELECT wkb FROM read_parquet('{parsed_roads.as_posix()}') "
                f"WHERE max_e >= {min_e} AND min_e <= {max_e} AND max_n >= {min_n} AND min_n <= {max_n}"
            ).fetchall()
            road_lines = [from_wkb(bytes(r[0])) for r in wkbs if r[0]]
    finally:
        con.close()

    tile_df = _compute_overture_tile(sub, raw_bldgs, road_lines)
    tmp_s = tile_silver.with_suffix(".parquet.tmp")
    tile_df.write_parquet(tmp_s, compression="zstd")
    tmp_s.replace(tile_silver)
    return slug, sub.height, raw_bldgs.height


def run_overture(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    """Fetch Overture Maps Buildings (single UK Hive-partitioned S3 scan) and build parallel Silver tiles."""
    from postcode.sources.osm_tiled import _build_adaptive_tile_jobs

    cfg.ensure_dirs()
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    release = discover_latest_overture_release()

    # Stage A: ONE DuckDB S3 scan written to local 0.5° x 0.5° Hive-partitioned Parquet
    uk_dir = _stage_a_fetch_uk_partitioned(cfg, manifest, release, onspd_path, force=force)

    # Stage B: Parallel adaptive Silver tiles
    spine = pl.read_parquet(onspd_path, columns=["easting", "northing"])
    silver_tile_dir = cfg.silver_dir / "overture_tiles"
    silver_tile_dir.mkdir(parents=True, exist_ok=True)

    pending_boxes, cached_count = _build_adaptive_tile_jobs(
        spine, silver_tile_dir, tile_size=25_000.0, dense_threshold=15_000, sub_divs=4, force=force
    )
    pending = [
        (
            slug,
            e0,
            e1,
            n0,
            n1,
            onspd_path.as_posix(),
            str(uk_dir),
            str(silver_tile_dir),
            str(cfg.bronze_dir),
        )
        for slug, e0, e1, n0, n1 in pending_boxes
    ]
    workers = max(1, min(6, (os.cpu_count() or 4) - 2))
    console.print(
        f"[cyan]Stage B — Overture Silver tiles ({release}): {len(pending)} tile job(s) remaining "
        f"({cached_count} cached) using {workers} workers...[/cyan]"
    )

    if pending:
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_single_overture_tile, job) for job in pending]
            for fut in as_completed(futs):
                slug, n_pc, n_b = fut.result()
                done += 1
                if done % 20 == 0 or done == len(pending) or len(pending) <= 20:
                    console.print(
                        f"  [dim]Overture tile {done}/{len(pending)} done ({slug}): "
                        f"{n_pc:,} postcodes, {n_b:,} footprints[/dim]"
                    )

    # Merge all tile Parquets into final Silver Parquet via DuckDB
    silver_path = cfg.silver_dir / "overture.parquet"
    glob_sql = (silver_tile_dir / "tile_*.parquet").as_posix()
    con = duckdb.connect()
    try:
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_parquet('{glob_sql}')
                WHERE postcode IN (SELECT postcode FROM read_parquet('{onspd_path.as_posix()}'))
                QUALIFY ROW_NUMBER() OVER (PARTITION BY postcode ORDER BY postcode) = 1
                ORDER BY postcode
            ) TO '{silver_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{silver_path.as_posix()}')").fetchall()[0][0]
    finally:
        con.close()

    manifest.record(
        "overture_buildings",
        version_id=f"{release}:uk_hive_tiled",
        metadata={
            "title": f"Overture Maps Buildings ({release})",
            "release": release,
            "tile_count": cached_count + len(pending),
            "row_count": row_count,
        },
    )
    console.print(
        f"[green]Built Silver Overture features:[/green] {silver_path} ([bold]{row_count:,}[/bold] postcodes × 16 features)"
    )
    return silver_path
