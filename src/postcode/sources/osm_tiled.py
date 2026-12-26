"""Scalable single-pass PBF -> BNG Parquet parser + resumable 50 km tiled OSM feature builder (1.8M postcodes)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import numpy as np
import osmium
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from rich.console import Console
from shapely import LineString, Point, Polygon, STRtree, from_wkb, to_wkb, unary_union

from postcode.config import PipelineConfig
from postcode.manifest import Manifest
from postcode.sources.osm import (
    CUL_DE_SAC_ELIGIBLE_CLASSES,
    DRIVABLE_HIGHWAYS,
    ESCAPE_ROAD_CLASSES,
    FARMLAND_LANDUSES,
    GARAGE_BUILDINGS,
    GATE_BARRIERS,
    IND_COMM_LANDUSES,
    MAJOR_ROAD_CLASSES,
    NTE_AMENITIES,
    PARK_LEISURES,
    PAVED_SURFACES,
    PRIVATE_ACCESS_VALUES,
    RAIL_VALUES,
    UNPAVED_SURFACES,
    WATERWAY_VALUES,
    RoadRecord,
    _area_share_within,
    _count_within,
    _nearest_dist,
    _normalize_road_class,
    _parse_bool_tag,
    _parse_lanes,
    _parse_maxspeed_mph,
)

console = Console()


class _BatchParquetWriter:
    """Streams rows in fixed-size batches to a Parquet file to keep peak RAM low."""

    def __init__(self, path: Path, schema: pa.Schema, batch_size: int = 100_000) -> None:
        self.path = path
        self.schema = schema
        self.batch_size = batch_size
        self._writer = pq.ParquetWriter(path, schema, compression="zstd")
        self._buf: dict[str, list[Any]] = {f.name: [] for f in schema}
        self._count = 0

    def append(self, row: dict[str, Any]) -> None:
        for k, v in row.items():
            self._buf[k].append(v)
        self._count += 1
        if self._count >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if self._count == 0:
            return
        table = pa.table(self._buf, schema=self.schema)
        self._writer.write_table(table)
        self._buf = {f.name: [] for f in self.schema}
        self._count = 0

    def close(self) -> None:
        self.flush()
        self._writer.close()


_ROADS_SCHEMA = pa.schema(
    [
        ("way_id", pa.int64()),
        ("name", pa.string()),
        ("min_e", pa.float32()),
        ("max_e", pa.float32()),
        ("min_n", pa.float32()),
        ("max_n", pa.float32()),
        ("raw_highway", pa.string()),
        ("road_class", pa.string()),
        ("maxspeed_mph", pa.float32()),
        ("is_oneway", pa.bool_()),
        ("lanes", pa.int16()),
        ("is_lit", pa.bool_()),
        ("is_paved", pa.bool_()),
        ("has_sidewalk", pa.bool_()),
        ("has_traffic_calming", pa.bool_()),
        ("is_noexit", pa.bool_()),
        ("is_roundabout", pa.bool_()),
        ("is_private", pa.bool_()),
        ("is_bridge", pa.bool_()),
        ("length_m", pa.float32()),
        ("sinuosity", pa.float32()),
        ("u_node", pa.int64()),
        ("v_node", pa.int64()),
        ("wkb", pa.binary()),
    ]
)

_AUX_LINES_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("min_e", pa.float32()),
        ("max_e", pa.float32()),
        ("min_n", pa.float32()),
        ("max_n", pa.float32()),
        ("wkb", pa.binary()),
    ]
)

_POIS_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("node_id", pa.int64()),
        ("e", pa.float32()),
        ("n", pa.float32()),
    ]
)

_BLDGS_SCHEMA = pa.schema(
    [
        ("min_e", pa.float32()),
        ("max_e", pa.float32()),
        ("min_n", pa.float32()),
        ("max_n", pa.float32()),
        ("area_m2", pa.float32()),
        ("is_garage", pa.bool_()),
        ("wkb", pa.binary()),
    ]
)

_LANDUSE_SCHEMA = pa.schema(
    [
        ("kind", pa.string()),
        ("min_e", pa.float32()),
        ("max_e", pa.float32()),
        ("min_n", pa.float32()),
        ("max_n", pa.float32()),
        ("wkb", pa.binary()),
    ]
)


class _StreamingOsmExtractor(osmium.SimpleHandler):
    """Single-pass streaming PBF parser writing BNG Parquet caches with bounded RAM."""

    def __init__(self, out_dir: Path) -> None:
        super().__init__()
        self.tx = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
        self.roads_w = _BatchParquetWriter(out_dir / "roads.parquet", _ROADS_SCHEMA, 50_000)
        self.aux_w = _BatchParquetWriter(out_dir / "aux_lines.parquet", _AUX_LINES_SCHEMA, 50_000)
        self.pois_w = _BatchParquetWriter(out_dir / "pois.parquet", _POIS_SCHEMA, 100_000)
        self.bldgs_w = _BatchParquetWriter(out_dir / "buildings.parquet", _BLDGS_SCHEMA, 50_000)
        self.lu_w = _BatchParquetWriter(out_dir / "landuse.parquet", _LANDUSE_SCHEMA, 50_000)
        self.road_count = 0
        self.bldg_count = 0
        self.poi_count = 0

    def close(self) -> None:
        self.roads_w.close()
        self.aux_w.close()
        self.pois_w.close()
        self.bldgs_w.close()
        self.lu_w.close()

    def _emit_poi(self, kind: str, e: float, n: float, node_id: int = 0) -> None:
        self.pois_w.append({"kind": kind, "node_id": node_id, "e": float(e), "n": float(n)})
        self.poi_count += 1

    def _classify_poi_tags(self, tags: Any, e: float, n: float, node_id: int = 0) -> None:
        amenity = tags.get("amenity")
        railway = tags.get("railway")
        leisure = tags.get("leisure")
        shop = tags.get("shop")
        landuse = tags.get("landuse")

        if amenity == "school":
            self._emit_poi("school", e, n, node_id)
        elif amenity == "parking":
            self._emit_poi("parking", e, n, node_id)
        elif amenity in NTE_AMENITIES:
            self._emit_poi("nte", e, n, node_id)
        elif amenity in {"fuel", "charging_station"}:
            self._emit_poi("petrol_ev", e, n, node_id)

        if railway in RAIL_VALUES:
            self._emit_poi("rail_station", e, n, node_id)
        if leisure in PARK_LEISURES:
            self._emit_poi("park", e, n, node_id)
        if shop is not None or landuse in {"retail", "commercial"}:
            self._emit_poi("retail", e, n, node_id)

    def node(self, n: Any) -> None:
        if not n.tags or not n.location.valid():
            return
        tags = n.tags
        hw = tags.get("highway")
        has_interest = bool(
            hw in {"turning_circle", "turning_loop", "mini_roundabout", "traffic_signals", "motorway_junction", "crossing", "bus_stop", "speed_camera"}
            or tags.get("noexit") == "yes"
            or tags.get("public_transport") == "platform"
            or tags.get("traffic_calming")
            or tags.get("barrier") in GATE_BARRIERS
            or tags.get("man_made") == "surveillance"
            or tags.get("surveillance")
            or tags.get("railway") in (RAIL_VALUES | {"level_crossing"})
            or tags.get("amenity") in ({"school", "parking", "fuel", "charging_station"} | NTE_AMENITIES)
            or tags.get("leisure") in PARK_LEISURES
            or tags.get("shop") is not None
        )
        if not has_interest:
            return

        e, nr = self.tx.transform(n.location.lon, n.location.lat)
        if not (0.0 <= e <= 700_000.0 and 0.0 <= nr <= 1_300_000.0):
            return

        if hw in {"turning_circle", "turning_loop"} or tags.get("noexit") == "yes":
            self._emit_poi("turning_circle", e, nr, n.id)
        if hw == "mini_roundabout":
            self._emit_poi("mini_roundabout", e, nr, n.id)
        elif hw == "traffic_signals":
            self._emit_poi("traffic_signal", e, nr, n.id)
        elif hw == "motorway_junction":
            self._emit_poi("motorway_junction", e, nr, n.id)
        elif hw == "crossing":
            self._emit_poi("crossing", e, nr, n.id)
        elif hw == "bus_stop" or tags.get("public_transport") == "platform":
            self._emit_poi("bus_stop", e, nr, n.id)
        elif hw == "speed_camera":
            self._emit_poi("speed_camera", e, nr, n.id)

        if tags.get("traffic_calming"):
            self._emit_poi("traffic_calming", e, nr, n.id)
        if tags.get("barrier") in GATE_BARRIERS:
            self._emit_poi("gate", e, nr, n.id)
        if tags.get("man_made") == "surveillance" or tags.get("surveillance"):
            self._emit_poi("cctv", e, nr, n.id)
        if tags.get("railway") == "level_crossing":
            self._emit_poi("level_crossing", e, nr, n.id)

        self._classify_poi_tags(tags, e, nr, n.id)

    def way(self, w: Any) -> None:
        if not w.tags or len(w.nodes) < 2:
            return
        tags = w.tags
        hw = tags.get("highway")
        bldg = tags.get("building")
        lu = tags.get("landuse")
        nat = tags.get("natural")
        ww = tags.get("waterway")
        has_poi = bool(
            tags.get("amenity") in ({"school", "parking", "fuel", "charging_station"} | NTE_AMENITIES)
            or tags.get("railway") in RAIL_VALUES
            or tags.get("leisure") in PARK_LEISURES
            or tags.get("shop") is not None
            or lu in {"retail", "commercial"}
        )
        is_cycle = hw == "cycleway" or (
            tags.get("cycleway") not in {None, "no", "none"}
            or tags.get("cycleway:left") not in {None, "no", "none"}
            or tags.get("cycleway:right") not in {None, "no", "none"}
        )
        is_water = (ww in WATERWAY_VALUES) or (nat == "water")
        is_landuse = (
            lu in ({"residential", "forest"} | FARMLAND_LANDUSES | IND_COMM_LANDUSES)
            or nat in {"wood", "forest"}
        )

        if not (hw in DRIVABLE_HIGHWAYS or bldg or has_poi or is_cycle or is_water or is_landuse):
            return

        lons: list[float] = []
        lats: list[float] = []
        nids: list[int] = []
        for nd in w.nodes:
            if nd.location.valid():
                lons.append(nd.location.lon)
                lats.append(nd.location.lat)
                nids.append(nd.ref)
        if len(lons) < 2:
            return

        es, ns = self.tx.transform(lons, lats)
        min_e, max_e = float(min(es)), float(max(es))
        min_n, max_n = float(min(ns)), float(max(ns))
        if max_e < 0.0 or min_e > 700_000.0 or max_n < 0.0 or min_n > 1_300_000.0:
            return

        coords_bng = list(zip(es, ns))

        if is_cycle:
            line = LineString(coords_bng)
            self.aux_w.append(
                {"kind": "cycleway", "min_e": min_e, "max_e": max_e, "min_n": min_n, "max_n": max_n, "wkb": to_wkb(line)}
            )

        if hw in DRIVABLE_HIGHWAYS:
            line = LineString(coords_bng)
            if hw == "service":
                kind = "driveway" if tags.get("service") == "driveway" else "service_lane"
                self.aux_w.append(
                    {"kind": kind, "min_e": min_e, "max_e": max_e, "min_n": min_n, "max_n": max_n, "wkb": to_wkb(line)}
                )
            else:
                road_class = _normalize_road_class(hw)
                length_m = float(line.length)
                chord = math.hypot(coords_bng[-1][0] - coords_bng[0][0], coords_bng[-1][1] - coords_bng[0][1])
                sinuosity = min((length_m / chord) if chord >= 5.0 else 1.0, 5.0)
                surf = (tags.get("surface") or "").strip().lower()
                is_paved = True if surf in PAVED_SURFACES else (False if surf in UNPAVED_SURFACES else None)
                is_roundabout = tags.get("junction") in {"roundabout", "circular"}
                is_private = (tags.get("access") or "").strip().lower() in PRIVATE_ACCESS_VALUES
                is_bridge = (tags.get("bridge") or "").strip().lower() not in {"", "no", "false"}

                if not is_roundabout and len(coords_bng) >= 3:
                    for p0, p1, p2 in zip(coords_bng[:-2], coords_bng[1:-1], coords_bng[2:]):
                        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
                        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
                        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                        if l1 >= 8.0 and l2 >= 8.0:
                            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                            if math.degrees(math.acos(cos_a)) >= 45.0:
                                self._emit_poi("sharp_bend", p1[0], p1[1])

                self.roads_w.append(
                    {
                        "way_id": w.id,
                        "name": (tags.get("name") or "").strip() or None,
                        "min_e": min_e,
                        "max_e": max_e,
                        "min_n": min_n,
                        "max_n": max_n,
                        "raw_highway": hw,
                        "road_class": road_class,
                        "maxspeed_mph": _parse_maxspeed_mph(tags.get("maxspeed"), road_class),
                        "is_oneway": tags.get("oneway") in {"yes", "1", "-1", "true"},
                        "lanes": _parse_lanes(tags.get("lanes")),
                        "is_lit": _parse_bool_tag(tags.get("lit")),
                        "is_paved": is_paved,
                        "has_sidewalk": _parse_bool_tag(tags.get("sidewalk")),
                        "has_traffic_calming": bool(tags.get("traffic_calming")),
                        "is_noexit": tags.get("noexit") == "yes",
                        "is_roundabout": is_roundabout,
                        "is_private": is_private,
                        "is_bridge": is_bridge,
                        "length_m": length_m,
                        "sinuosity": sinuosity,
                        "u_node": nids[0],
                        "v_node": nids[-1],
                        "wkb": to_wkb(line),
                    }
                )
                self.road_count += 1

        is_closed = len(coords_bng) >= 4 and nids[0] == nids[-1]
        if bldg and bldg != "no" and is_closed:
            poly = Polygon(coords_bng)
            if poly.is_valid and poly.area >= 4.0:
                self.bldgs_w.append(
                    {
                        "min_e": min_e,
                        "max_e": max_e,
                        "min_n": min_n,
                        "max_n": max_n,
                        "area_m2": float(poly.area),
                        "is_garage": bldg.lower() in GARAGE_BUILDINGS,
                        "wkb": to_wkb(poly),
                    }
                )
                self.bldg_count += 1

        if has_poi:
            cx, cy = (min_e + max_e) * 0.5, (min_n + max_n) * 0.5
            self._classify_poi_tags(tags, cx, cy)

        if is_water:
            if nat == "water" and is_closed:
                p = Polygon(coords_bng)
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_valid and not p.is_empty and p.area >= 10.0:
                    self.lu_w.append(
                        {"kind": "water", "min_e": min_e, "max_e": max_e, "min_n": min_n, "max_n": max_n, "wkb": to_wkb(p)}
                    )
            else:
                self.aux_w.append(
                    {"kind": "water", "min_e": min_e, "max_e": max_e, "min_n": min_n, "max_n": max_n, "wkb": to_wkb(LineString(coords_bng))}
                )

        if is_landuse and is_closed:
            p = Polygon(coords_bng)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_valid and not p.is_empty and p.area >= 10.0:
                if lu == "residential":
                    k = "residential"
                elif lu in IND_COMM_LANDUSES:
                    k = "ind_comm"
                elif lu in FARMLAND_LANDUSES:
                    k = "farmland"
                else:
                    k = "woodland"
                self.lu_w.append(
                    {"kind": k, "min_e": min_e, "max_e": max_e, "min_n": min_n, "max_n": max_n, "wkb": to_wkb(p)}
                )


def ensure_parsed_osm_cache(cfg: PipelineConfig, manifest: Manifest, pbf_paths: list[Path], force: bool = False) -> Path:
    """Parse GB PBF(s) once into compact BNG Parquet tables in data/bronze/osm/parsed/."""
    parsed_dir = cfg.bronze_dir / "osm" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    roads_pq = parsed_dir / "roads.parquet"

    pbf_sig = "|".join(f"{p.name}:{p.stat().st_size}" for p in pbf_paths)
    if not force and manifest.is_up_to_date("osm_parsed", pbf_sig, roads_pq):
        console.print(f"[green]Parsed OSM Parquet cache already up to date[/green] ({parsed_dir})")
        return parsed_dir

    console.print(f"[cyan]Single-pass streaming parse of {len(pbf_paths)} OSM PBF(s) into BNG Parquet cache...[/cyan]")
    handler = _StreamingOsmExtractor(parsed_dir)
    try:
        for pbf in pbf_paths:
            console.print(f"  [dim]Parsing {pbf.name}...[/dim]")
            handler.apply_file(str(pbf), locations=True)
    finally:
        handler.close()

    manifest.record(
        "osm_parsed",
        version_id=pbf_sig,
        metadata={
            "title": "Parsed OSM BNG Parquet Cache",
            "roads": handler.road_count,
            "buildings": handler.bldg_count,
            "pois": handler.poi_count,
        },
    )
    console.print(
        f"[green]Cached OSM primitives:[/green] {handler.road_count:,} roads, "
        f"{handler.bldg_count:,} buildings, {handler.poi_count:,} POIs"
    )
    return parsed_dir


def _process_single_osm_tile(args: tuple) -> tuple[str, int, int]:
    """Top-level Windows-safe worker function for parallel BNG box OSM tile processing."""
    slug, e0, e1, n0, n1, onspd_pq, parsed_dir_str, silver_tile_dir_str, pad = args
    tile_out = Path(silver_tile_dir_str) / f"{slug}.parquet"
    parsed_dir = Path(parsed_dir_str)

    con = duckdb.connect()
    try:
        sub = pl.from_arrow(
            con.sql(
                f"""
                SELECT postcode, easting, northing, urban_rural_code
                FROM read_parquet('{onspd_pq}')
                WHERE easting >= {e0} AND easting < {e1}
                  AND northing >= {n0} AND northing < {n1}
                """
            ).to_arrow_table()
        )
        if sub.height == 0:
            return slug, 0, 0

        eastings = sub["easting"].to_numpy().astype(np.float64)
        northings = sub["northing"].to_numpy().astype(np.float64)
        ur_codes = sub["urban_rural_code"].to_list()
        min_e, max_e = float(eastings.min()) - pad, float(eastings.max()) + pad
        min_n, max_n = float(northings.min()) - pad, float(northings.max()) + pad

        roads_pq = (parsed_dir / "roads.parquet").as_posix()
        aux_pq = (parsed_dir / "aux_lines.parquet").as_posix()
        pois_pq = (parsed_dir / "pois.parquet").as_posix()
        bldgs_pq = (parsed_dir / "buildings.parquet").as_posix()
        lu_pq = (parsed_dir / "landuse.parquet").as_posix()

        r_df = pl.from_arrow(
            con.sql(
                f"SELECT * FROM read_parquet('{roads_pq}') "
                f"WHERE max_e >= {min_e} AND min_e <= {max_e} AND max_n >= {min_n} AND min_n <= {max_n}"
            ).to_arrow_table()
        )
        a_df = pl.from_arrow(
            con.sql(
                f"SELECT kind, wkb FROM read_parquet('{aux_pq}') "
                f"WHERE max_e >= {min_e} AND min_e <= {max_e} AND max_n >= {min_n} AND min_n <= {max_n}"
            ).to_arrow_table()
        )
        p_df = pl.from_arrow(
            con.sql(
                f"SELECT kind, node_id, e, n FROM read_parquet('{pois_pq}') "
                f"WHERE e BETWEEN {min_e} AND {max_e} AND n BETWEEN {min_n} AND {max_n}"
            ).to_arrow_table()
        )
        b_df = pl.from_arrow(
            con.sql(
                f"SELECT area_m2, is_garage, wkb FROM read_parquet('{bldgs_pq}') "
                f"WHERE max_e >= {min_e} AND min_e <= {max_e} AND max_n >= {min_n} AND min_n <= {max_n}"
            ).to_arrow_table()
        )
        lu_df = pl.from_arrow(
            con.sql(
                f"SELECT kind, wkb FROM read_parquet('{lu_pq}') "
                f"WHERE max_e >= {min_e} AND min_e <= {max_e} AND max_n >= {min_n} AND min_n <= {max_n}"
            ).to_arrow_table()
        )
    finally:
        con.close()

    tile_df = _compute_osm_tile(
        sub["postcode"], eastings, northings, ur_codes, min_e, max_e, min_n, max_n, r_df, a_df, p_df, b_df, lu_df
    )
    tmp_out = tile_out.with_suffix(".parquet.tmp")
    tile_df.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(tile_out)
    return slug, sub.height, r_df.height


def _build_adaptive_tile_jobs(
    spine: pl.DataFrame,
    silver_tile_dir: Path,
    tile_size: float = 25_000.0,
    dense_threshold: int = 15_000,
    sub_divs: int = 4,
    force: bool = False,
) -> tuple[list[tuple[str, float, float, float, float]], int]:
    """Build BNG tile boxes, subdividing dense urban tiles (>15k postcodes) into 4x4 sub-tiles."""
    counts = (
        spine.select(
            (pl.col("easting") // tile_size).cast(pl.Int32).alias("tx"),
            (pl.col("northing") // tile_size).cast(pl.Int32).alias("ty"),
        )
        .group_by(["tx", "ty"])
        .len()
        .sort(["tx", "ty"])
    )
    pending_boxes: list[tuple[str, float, float, float, float]] = []
    cached_count = 0
    sub_step = tile_size / sub_divs

    for tx_i, ty_i, cnt in counts.iter_rows():
        parent_slug = f"tile_{tx_i}_{ty_i}"
        if not force and (silver_tile_dir / f"{parent_slug}.parquet").exists():
            cached_count += 1
            continue
        base_e = tx_i * tile_size
        base_n = ty_i * tile_size
        if cnt > dense_threshold:
            for sx in range(sub_divs):
                for sy in range(sub_divs):
                    s_slug = f"{parent_slug}_s{sx}_{sy}"
                    if not force and (silver_tile_dir / f"{s_slug}.parquet").exists():
                        cached_count += 1
                        continue
                    pending_boxes.append(
                        (
                            s_slug,
                            base_e + sx * sub_step,
                            base_e + (sx + 1) * sub_step,
                            base_n + sy * sub_step,
                            base_n + (sy + 1) * sub_step,
                        )
                    )
        else:
            pending_boxes.append((parent_slug, base_e, base_e + tile_size, base_n, base_n + tile_size))
    return pending_boxes, cached_count


def build_osm_silver_tiled(cfg: PipelineConfig, manifest: Manifest, pbf_paths: list[Path], force: bool = False) -> Path:
    """Process full-UK OSM features in resumable parallel adaptive BNG tiles from cached Parquet primitives."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    parsed_dir = ensure_parsed_osm_cache(cfg, manifest, pbf_paths, force=force)

    spine_cols = pl.read_parquet_schema(onspd_path).names()
    has_country = "country_code" in spine_cols
    load_cols = ["easting", "northing"] + (["country_code"] if has_country else [])
    spine = pl.read_parquet(onspd_path, columns=load_cols)
    covers_ni = any(("ireland" in r.lower() or "british-isles" in r.lower()) for r in cfg.osm_regions)
    if has_country and not covers_ni:
        spine = spine.filter(pl.col("country_code") != "N92000002")

    silver_tile_dir = cfg.silver_dir / "osm_tiles"
    silver_tile_dir.mkdir(parents=True, exist_ok=True)

    pending_boxes, cached_count = _build_adaptive_tile_jobs(spine, silver_tile_dir, force=force)
    pending = [
        (slug, e0, e1, n0, n1, onspd_path.as_posix(), str(parsed_dir), str(silver_tile_dir), float(cfg.bbox_pad_m))
        for slug, e0, e1, n0, n1 in pending_boxes
    ]
    workers = max(1, min(6, (os.cpu_count() or 4) - 2))
    console.print(
        f"[cyan]Processing OSM features: {len(pending)} tile job(s) remaining "
        f"({cached_count} cached) using {workers} workers...[/cyan]"
    )

    if pending:
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_single_osm_tile, job) for job in pending]
            for fut in as_completed(futs):
                slug, n_pc, n_rd = fut.result()
                done += 1
                if done % 5 == 0 or done == len(pending) or len(pending) <= 20:
                    console.print(
                        f"  [dim]OSM job {done}/{len(pending)} done ({slug}): "
                        f"{n_pc:,} postcodes, {n_rd:,} roads[/dim]"
                    )

    # Merge all tiles and LEFT JOIN onto full ONSPD spine so uncovered NI rows are cleanly NULL
    silver_path = cfg.silver_dir / "osm.parquet"
    glob_sql = (silver_tile_dir / "tile_*.parquet").as_posix()
    ni_filter = "AND s.country_code != 'N92000002'" if (has_country and not covers_ni) else ""
    con = duckdb.connect()
    try:
        con.execute(
            f"""
            COPY (
                WITH tiles AS (
                    SELECT * FROM read_parquet('{glob_sql}')
                    QUALIFY ROW_NUMBER() OVER (PARTITION BY postcode ORDER BY postcode) = 1
                )
                SELECT s.postcode, t.* EXCLUDE (postcode)
                FROM read_parquet('{onspd_path.as_posix()}') s
                LEFT JOIN tiles t ON s.postcode = t.postcode {ni_filter}
                ORDER BY s.postcode
            ) TO '{silver_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        row_count = con.sql(f"SELECT COUNT(*) FROM read_parquet('{silver_path.as_posix()}')").fetchall()[0][0]
    finally:
        con.close()

    console.print(f"[green]Built Silver OSM features (tiled):[/green] {silver_path} ([bold]{row_count:,}[/bold] postcodes)")
    return silver_path


def _compute_osm_tile(
    postcodes: pl.Series,
    eastings: np.ndarray,
    northings: np.ndarray,
    urban_rural_codes: list[str | None],
    min_e: float,
    max_e: float,
    min_n: float,
    max_n: float,
    r_df: pl.DataFrame,
    a_df: pl.DataFrame,
    p_df: pl.DataFrame,
    b_df: pl.DataFrame,
    lu_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute all 74 OSM features for a single 50 km tile of postcodes."""
    n_pc = len(eastings)
    pc_pts = [Point(float(e), float(n)) for e, n in zip(eastings, northings)]

    # Reconstruct RoadRecords
    roads: list[RoadRecord] = []
    if r_df.height > 0:
        for row in r_df.iter_rows(named=True):
            geom = from_wkb(row["wkb"])
            roads.append(
                RoadRecord(
                    way_id=row["way_id"],
                    name=row["name"],
                    geom=geom,
                    node_ids=[row["u_node"], row["v_node"]],
                    raw_highway=row["raw_highway"],
                    road_class=row["road_class"],
                    maxspeed_mph=row["maxspeed_mph"],
                    is_oneway=bool(row["is_oneway"]),
                    lanes=row["lanes"],
                    is_lit=row["is_lit"],
                    is_paved=row["is_paved"],
                    has_sidewalk=row["has_sidewalk"],
                    has_traffic_calming=bool(row["has_traffic_calming"]),
                    is_noexit=bool(row["is_noexit"]),
                    is_roundabout=bool(row["is_roundabout"]),
                    is_private=bool(row["is_private"]),
                    is_bridge=bool(row["is_bridge"]),
                    length_m=float(row["length_m"]),
                    sinuosity=float(row["sinuosity"]),
                )
            )

    # Group POIs by kind
    poi_map: dict[str, list[Point]] = {}
    turning_circle_nids: set[int] = set()
    if p_df.height > 0:
        for kind, nid, pe, pn in p_df.iter_rows():
            poi_map.setdefault(kind, []).append(Point(float(pe), float(pn)))
            if kind == "turning_circle" and nid:
                turning_circle_nids.add(int(nid))

    # Aux lines
    aux_map: dict[str, list[LineString]] = {}
    if a_df.height > 0:
        for kind, wkb_b in a_df.iter_rows():
            aux_map.setdefault(kind, []).append(from_wkb(wkb_b))

    # Landuse & water polygons
    lu_map: dict[str, list[Polygon]] = {}
    if lu_df.height > 0:
        for kind, wkb_b in lu_df.iter_rows():
            lu_map.setdefault(kind, []).append(from_wkb(wkb_b))

    # Road graph topology (endpoint graph)
    G = nx.Graph()
    node_coords: dict[int, tuple[float, float]] = {}
    for road in roads:
        u, v = road.node_ids[0], road.node_ids[-1]
        c0 = road.geom.coords[0]
        c1 = road.geom.coords[-1]
        if u not in node_coords:
            node_coords[u] = (c0[0], c0[1])
        if v not in node_coords:
            node_coords[v] = (c1[0], c1[1])
        if u != v:
            w_len = max(road.length_m, 1.0)
            if G.has_edge(u, v):
                if w_len < G[u][v]["weight"]:
                    G[u][v]["weight"] = w_len
            else:
                G.add_edge(u, v, weight=w_len)

    edge_margin = 100.0
    def _near_edge(xy: tuple[float, float]) -> bool:
        return xy[0] <= min_e + edge_margin or xy[0] >= max_e - edge_margin or xy[1] <= min_n + edge_margin or xy[1] >= max_n - edge_margin

    core2_nodes = set(nx.k_core(G, k=2).nodes()) if G.number_of_nodes() > 0 else set()
    if G.number_of_nodes() > 2:
        node_bet = nx.betweenness_centrality(G, k=min(150, G.number_of_nodes()), weight="weight", normalized=True, seed=42)
    else:
        node_bet = {}
    road_betweenness = np.array(
        [max(node_bet.get(r.node_ids[0], 0.0), node_bet.get(r.node_ids[-1], 0.0)) for r in roads],
        dtype=np.float64,
    )

    junction_pts: list[Point] = []
    dead_end_pts: list[Point] = list(poi_map.get("turning_circle", []))
    graph_node_pts: list[Point] = []
    graph_node_degs: list[int] = []
    for nid, deg in G.degree():
        xy = node_coords.get(nid)
        if xy is None:
            continue
        pt = Point(xy)
        if deg >= 3:
            junction_pts.append(pt)
            graph_node_pts.append(pt)
            graph_node_degs.append(deg)
        elif deg == 1 and not _near_edge(xy):
            dead_end_pts.append(pt)
            graph_node_pts.append(pt)
            graph_node_degs.append(deg)

    road_is_cul = np.zeros(len(roads), dtype=bool)
    for idx, road in enumerate(roads):
        if road.road_class not in CUL_DE_SAC_ELIGIBLE_CLASSES or road.is_roundabout:
            continue
        if road.is_noexit:
            road_is_cul[idx] = True
            continue
        for ep in (road.node_ids[0], road.node_ids[-1]):
            xy = node_coords.get(ep)
            if xy is not None and not _near_edge(xy) and (ep in turning_circle_nids or ep not in core2_nodes):
                road_is_cul[idx] = True
                break

    # Spatial indexes
    road_geoms = [r.geom for r in roads]
    road_tree = STRtree(road_geoms) if road_geoms else None
    tagged_spd_roads = [r for r in roads if r.maxspeed_mph is not None]
    tagged_spd_geoms = [r.geom for r in tagged_spd_roads]
    tagged_spd_tree = STRtree(tagged_spd_geoms) if tagged_spd_geoms else None

    escape_tree = STRtree([r.geom for r in roads if r.road_class in ESCAPE_ROAD_CLASSES]) if any(r.road_class in ESCAPE_ROAD_CLASSES for r in roads) else None
    mway_jcts = poi_map.get("motorway_junction", []) + [r.geom for r in roads if r.raw_highway == "motorway_link"]
    mway_jct_tree = STRtree(mway_jcts) if mway_jcts else None
    roundabout_geoms = [r.geom for r in roads if r.is_roundabout] + poi_map.get("mini_roundabout", [])
    roundabout_tree = STRtree(roundabout_geoms) if roundabout_geoms else None
    calming_geoms = [r.geom for r in roads if r.has_traffic_calming] + poi_map.get("traffic_calming", [])
    calming_tree = STRtree(calming_geoms) if calming_geoms else None
    bridge_geoms = [r.geom for r in roads if r.is_bridge]
    bridge_tree = STRtree(bridge_geoms) if bridge_geoms else None
    water_geoms = aux_map.get("water", []) + lu_map.get("water", [])
    water_tree = STRtree(water_geoms) if water_geoms else None

    def _mk_tree(items: list) -> STRtree | None:
        return STRtree(items) if items else None

    junction_tree = _mk_tree(junction_pts)
    dead_end_tree = _mk_tree(dead_end_pts)
    graph_node_tree = _mk_tree(graph_node_pts)
    signal_tree = _mk_tree(poi_map.get("traffic_signal", []))
    driveway_tree = _mk_tree(aux_map.get("driveway", []))
    service_lane_tree = _mk_tree(aux_map.get("service_lane", []))
    cycleway_list = aux_map.get("cycleway", [])
    cycleway_tree = _mk_tree(cycleway_list)
    crossing_tree = _mk_tree(poi_map.get("crossing", []))
    bus_tree = _mk_tree(poi_map.get("bus_stop", []))
    rail_tree = _mk_tree(poi_map.get("rail_station", []))
    school_tree = _mk_tree(poi_map.get("school", []))
    parking_tree = _mk_tree(poi_map.get("parking", []))
    nte_tree = _mk_tree(poi_map.get("nte", []))
    retail_tree = _mk_tree(poi_map.get("retail", []))
    park_tree = _mk_tree(poi_map.get("park", []))
    petrol_tree = _mk_tree(poi_map.get("petrol_ev", []))
    gate_tree = _mk_tree(poi_map.get("gate", []))
    cctv_tree = _mk_tree(poi_map.get("cctv", []))
    speed_cam_tree = _mk_tree(poi_map.get("speed_camera", []))
    level_cross_tree = _mk_tree(poi_map.get("level_crossing", []))
    sharp_bend_tree = _mk_tree(poi_map.get("sharp_bend", []))

    # Buildings
    bldg_polys = [from_wkb(w) for w in b_df["wkb"].to_list()] if b_df.height > 0 else []
    bldg_tree = _mk_tree(bldg_polys)
    bldg_areas = b_df["area_m2"].to_numpy().astype(np.float64) if b_df.height > 0 else np.array([], dtype=np.float64)
    bldg_garage_proxy = (
        (b_df["is_garage"].to_numpy().astype(bool) | ((bldg_areas >= 12.0) & (bldg_areas <= 40.0)))
        if b_df.height > 0
        else np.array([], dtype=bool)
    )
    if bldg_polys and road_tree is not None:
        b_nr = road_tree.nearest([p.centroid for p in bldg_polys])
        bldg_setback_m = np.array([bldg_polys[i].distance(road_geoms[int(b_nr[i])]) for i in range(len(bldg_polys))], dtype=np.float64)
    else:
        bldg_setback_m = np.array([], dtype=np.float64)

    buf_100 = [pt.buffer(100.0) for pt in pc_pts]
    buf_150 = [pt.buffer(150.0) for pt in pc_pts]
    buf_250 = [pt.buffer(250.0) for pt in pc_pts]
    buf_500 = [pt.buffer(500.0) for pt in pc_pts]
    buf_1000 = [pt.buffer(1000.0) for pt in pc_pts]
    buf_2000 = [pt.buffer(2000.0) for pt in pc_pts]

    if road_tree is not None:
        nearest_road_idx = road_tree.nearest(pc_pts)
        nearest_road_dist_m = np.array([pc_pts[i].distance(road_geoms[int(nearest_road_idx[i])]) for i in range(n_pc)], dtype=np.float64)
        nearest_roads = [roads[int(i)] for i in nearest_road_idx]
    else:
        nearest_road_idx = np.zeros(n_pc, dtype=int)
        nearest_road_dist_m = np.full(n_pc, np.nan, dtype=np.float64)
        nearest_roads = []

    if tagged_spd_tree is not None:
        n_ts_idx = tagged_spd_tree.nearest(pc_pts)
        nearest_ts_mph = np.array([tagged_spd_roads[int(i)].maxspeed_mph for i in n_ts_idx], dtype=np.float64)
        nearest_ts_dist_m = np.array([pc_pts[i].distance(tagged_spd_geoms[int(n_ts_idx[i])]) for i in range(n_pc)], dtype=np.float64)
    else:
        nearest_ts_mph = np.full(n_pc, np.nan, dtype=np.float64)
        nearest_ts_dist_m = np.full(n_pc, np.nan, dtype=np.float64)

    # 500m road metrics
    road_density_500m = np.zeros(n_pc, dtype=np.float64)
    sinuosity_mean_500m = np.full(n_pc, np.nan, dtype=np.float64)
    sinuosity_max_500m = np.full(n_pc, np.nan, dtype=np.float64)
    pct_lit_500m = np.full(n_pc, np.nan, dtype=np.float64)
    pct_unpaved_500m = np.full(n_pc, np.nan, dtype=np.float64)
    if road_tree is not None:
        idx_pc, idx_rd = road_tree.query(buf_500, predicate="intersects")
        if len(idx_pc):
            order = np.argsort(idx_pc)
            idx_pc_s, idx_rd_s = idx_pc[order], idx_rd[order]
            splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
            area_500_km2 = math.pi * (0.5**2)
            for g_pc, g_rd in zip(np.split(idx_pc_s, splits), np.split(idx_rd_s, splits)):
                p_i = int(g_pc[0])
                b = buf_500[p_i]
                tot = lit_t = lit_y = sf_t = sf_u = 0.0
                sins: list[float] = []
                for r_i in g_rd:
                    r = roads[int(r_i)]
                    il = r.geom.intersection(b).length
                    if il > 0:
                        tot += il
                        sins.append(r.sinuosity)
                        if r.is_lit is not None:
                            lit_t += il
                            if r.is_lit:
                                lit_y += il
                        if r.is_paved is not None:
                            sf_t += il
                            if not r.is_paved:
                                sf_u += il
                road_density_500m[p_i] = (tot / 1000.0) / area_500_km2
                if sins:
                    sinuosity_mean_500m[p_i] = float(np.mean(sins))
                    sinuosity_max_500m[p_i] = float(np.max(sins))
                if lit_t > 0:
                    pct_lit_500m[p_i] = lit_y / lit_t
                if sf_t > 0:
                    pct_unpaved_500m[p_i] = sf_u / sf_t

    area_500_m2 = math.pi * (500.0**2)
    pct_lu_res_500m = _area_share_within(lu_map.get("residential", []), buf_500, area_500_m2)
    pct_lu_ind_500m = _area_share_within(lu_map.get("ind_comm", []), buf_500, area_500_m2)
    pct_lu_farm_500m = _area_share_within(lu_map.get("farmland", []), buf_500, area_500_m2)
    pct_lu_wood_500m = _area_share_within(lu_map.get("woodland", []), buf_500, area_500_m2)

    pct_20_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_30_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_40_50_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_60plus_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_major_1km = np.zeros(n_pc, dtype=np.float64)
    if road_tree is not None:
        idx_pc, idx_rd = road_tree.query(buf_1000, predicate="intersects")
        if len(idx_pc):
            order = np.argsort(idx_pc)
            idx_pc_s, idx_rd_s = idx_pc[order], idx_rd[order]
            splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
            for g_pc, g_rd in zip(np.split(idx_pc_s, splits), np.split(idx_rd_s, splits)):
                p_i = int(g_pc[0])
                b = buf_1000[p_i]
                tot = maj = spd_t = s20 = s30 = s40 = s60 = 0.0
                for r_i in g_rd:
                    r = roads[int(r_i)]
                    il = r.geom.intersection(b).length
                    if il <= 0:
                        continue
                    tot += il
                    if r.road_class in MAJOR_ROAD_CLASSES:
                        maj += il
                    if r.maxspeed_mph is not None:
                        spd_t += il
                        if r.maxspeed_mph <= 20:
                            s20 += il
                        elif r.maxspeed_mph <= 30:
                            s30 += il
                        elif r.maxspeed_mph <= 50:
                            s40 += il
                        else:
                            s60 += il
                if tot > 0:
                    pct_major_1km[p_i] = maj / tot
                if spd_t > 0:
                    pct_20_1km[p_i] = s20 / spd_t
                    pct_30_1km[p_i] = s30 / spd_t
                    pct_40_50_1km[p_i] = s40 / spd_t
                    pct_60plus_1km[p_i] = s60 / spd_t

    road_deg_mean_250m = np.full(n_pc, np.nan, dtype=np.float64)
    if graph_node_tree is not None:
        deg_arr = np.array(graph_node_degs, dtype=np.float64)
        idx_pc, idx_nd = graph_node_tree.query(buf_250, predicate="intersects")
        if len(idx_pc):
            sums = np.bincount(idx_pc, weights=deg_arr[idx_nd], minlength=n_pc)
            cnts = np.bincount(idx_pc, minlength=n_pc)
            m = cnts > 0
            road_deg_mean_250m[m] = sums[m] / cnts[m]

    cycleway_km_1km = np.zeros(n_pc, dtype=np.float64)
    if cycleway_tree is not None:
        idx_pc, idx_cw = cycleway_tree.query(buf_1000, predicate="intersects")
        for p_i, c_i in zip(idx_pc, idx_cw):
            cycleway_km_1km[p_i] += cycleway_list[int(c_i)].intersection(buf_1000[int(p_i)]).length / 1000.0

    # Estimated speed limit
    adj_spd: dict[int, float] = {}
    if tagged_spd_tree is not None and nearest_roads:
        idx_p, idx_t = tagged_spd_tree.query(buf_150, predicate="intersects")
        best_d: dict[int, float] = {}
        for p_i, t_i in zip(idx_p, idx_t):
            pi = int(p_i)
            cand = tagged_spd_roads[int(t_i)]
            if cand.road_class == nearest_roads[pi].road_class and cand.maxspeed_mph is not None:
                d = pc_pts[pi].distance(cand.geom)
                if pi not in best_d or d < best_d[pi]:
                    best_d[pi] = d
                    adj_spd[pi] = cand.maxspeed_mph

    speed_est_mph: list[float | None] = []
    speed_est_src: list[str | None] = []
    for i in range(n_pc):
        if not nearest_roads:
            speed_est_mph.append(None)
            speed_est_src.append(None)
            continue
        r = nearest_roads[i]
        if r.maxspeed_mph is not None:
            speed_est_mph.append(r.maxspeed_mph)
            speed_est_src.append("tagged")
        elif i in adj_spd:
            speed_est_mph.append(adj_spd[i])
            speed_est_src.append("adjacent_same_class")
        else:
            ur = (urban_rural_codes[i] or "").upper()
            is_rural = ur.startswith(("R", "D", "E", "F"))
            if r.road_class == "motorway":
                speed_est_mph.append(70.0)
                speed_est_src.append("uk_default")
            elif r.road_class in {"residential", "living_street"}:
                if not np.isnan(pct_20_1km[i]) and pct_20_1km[i] >= 0.5:
                    speed_est_mph.append(20.0)
                    speed_est_src.append("uk_default_20zone")
                else:
                    speed_est_mph.append(30.0)
                    speed_est_src.append("uk_default")
            elif r.road_class in {"trunk", "primary", "secondary", "tertiary", "unclassified"}:
                speed_est_mph.append(60.0 if is_rural else 30.0)
                speed_est_src.append("uk_default")
            else:
                speed_est_mph.append(30.0)
                speed_est_src.append("uk_default")

    # OSM buildings
    bldg_cnt_100m = np.zeros(n_pc, dtype=np.int32)
    bldg_area_med_100m = np.full(n_pc, np.nan, dtype=np.float64)
    bldg_cov_100m = np.zeros(n_pc, dtype=np.float64)
    bldg_setback_med_100m = np.full(n_pc, np.nan, dtype=np.float64)
    garages_100m = np.zeros(n_pc, dtype=np.int32)
    garages_250m = np.zeros(n_pc, dtype=np.int32)
    if bldg_tree is not None:
        area_100_m2 = math.pi * (100.0**2)
        idx_pc, idx_bl = bldg_tree.query(buf_100, predicate="intersects")
        if len(idx_pc):
            order = np.argsort(idx_pc)
            idx_pc_s, idx_bl_s = idx_pc[order], idx_bl[order]
            splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
            for g_pc, g_bl in zip(np.split(idx_pc_s, splits), np.split(idx_bl_s, splits)):
                p_i = int(g_pc[0])
                bldg_cnt_100m[p_i] = len(g_bl)
                areas = bldg_areas[g_bl]
                bldg_area_med_100m[p_i] = float(np.median(areas))
                bldg_cov_100m[p_i] = min(float(np.sum(areas)) / area_100_m2, 1.0)
                if len(bldg_setback_m):
                    bldg_setback_med_100m[p_i] = float(np.median(bldg_setback_m[g_bl]))
                garages_100m[p_i] = int(np.sum(bldg_garage_proxy[g_bl]))
        idx_pc2, idx_bl2 = bldg_tree.query(buf_250, predicate="intersects")
        if len(idx_pc2):
            garages_250m = np.bincount(idx_pc2, weights=bldg_garage_proxy[idx_bl2].astype(np.int32), minlength=n_pc).astype(np.int32)

    return pl.DataFrame(
        {
            "postcode": postcodes,
            "osm_nearest_road_name": [r.name for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_dist_m": np.round(nearest_road_dist_m, 1),
            "osm_nearest_road_class": [r.road_class for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_is_major": [r.road_class in MAJOR_ROAD_CLASSES for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_maxspeed_mph": [r.maxspeed_mph for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_speed_est_mph": speed_est_mph,
            "osm_nearest_road_speed_source": speed_est_src,
            "osm_nearest_tagged_speed_mph": nearest_ts_mph,
            "osm_nearest_tagged_speed_dist_m": np.round(nearest_ts_dist_m, 1),
            "osm_nearest_road_is_oneway": [r.is_oneway for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_lanes": [r.lanes for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_is_lit": [r.is_lit for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_is_paved": [r.is_paved for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_has_sidewalk": [r.has_sidewalk for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_is_private": [r.is_private for r in nearest_roads] if nearest_roads else [None] * n_pc,
            "osm_nearest_road_betweenness": np.round(road_betweenness[nearest_road_idx], 5) if len(road_betweenness) else np.full(n_pc, np.nan),
            "osm_traffic_calming_100m": _count_within(calming_tree, buf_100),
            "osm_gates_100m": _count_within(gate_tree, buf_100),
            "osm_cctv_250m": _count_within(cctv_tree, buf_250),
            "osm_is_cul_de_sac": [bool(road_is_cul[i]) for i in nearest_road_idx] if len(road_is_cul) else [None] * n_pc,
            "osm_dead_end_dist_m": np.round(_nearest_dist(dead_end_tree, pc_pts), 1),
            "osm_road_degree_mean_250m": np.round(road_deg_mean_250m, 2),
            "osm_junctions_250m": _count_within(junction_tree, buf_250),
            "osm_junctions_500m": _count_within(junction_tree, buf_500),
            "osm_roundabouts_500m": _count_within(roundabout_tree, buf_500),
            "osm_roundabouts_1000m": _count_within(roundabout_tree, buf_1000),
            "osm_traffic_signals_500m": _count_within(signal_tree, buf_500),
            "osm_traffic_signals_1000m": _count_within(signal_tree, buf_1000),
            "osm_road_density_km_per_km2_500m": np.round(road_density_500m, 2),
            "osm_road_sinuosity_mean_500m": np.round(sinuosity_mean_500m, 3),
            "osm_road_sinuosity_max_500m": np.round(sinuosity_max_500m, 3),
            "osm_sharp_bends_500m": _count_within(sharp_bend_tree, buf_500),
            "osm_bridges_500m": _count_within(bridge_tree, buf_500),
            "osm_pct_roads_lit_500m": np.round(pct_lit_500m, 3),
            "osm_pct_roads_unpaved_500m": np.round(pct_unpaved_500m, 3),
            "osm_dist_water_m": np.round(_nearest_dist(water_tree, pc_pts), 1),
            "osm_dist_speed_camera_m": np.round(_nearest_dist(speed_cam_tree, pc_pts), 1),
            "osm_speed_cameras_2000m": _count_within(speed_cam_tree, buf_2000),
            "osm_dist_level_crossing_m": np.round(_nearest_dist(level_cross_tree, pc_pts), 1),
            "osm_pct_landuse_residential_500m": np.round(pct_lu_res_500m, 3),
            "osm_pct_landuse_ind_comm_500m": np.round(pct_lu_ind_500m, 3),
            "osm_pct_landuse_farmland_500m": np.round(pct_lu_farm_500m, 3),
            "osm_pct_landuse_woodland_500m": np.round(pct_lu_wood_500m, 3),
            "osm_dist_motorway_junction_m": np.round(_nearest_dist(mway_jct_tree, pc_pts), 1),
            "osm_dist_major_road_m": np.round(_nearest_dist(escape_tree, pc_pts), 1),
            "osm_pct_major_road_1000m": np.round(pct_major_1km, 3),
            "osm_pct_road_20mph_1000m": np.round(pct_20_1km, 3),
            "osm_pct_road_30mph_1000m": np.round(pct_30_1km, 3),
            "osm_pct_road_40_50mph_1000m": np.round(pct_40_50_1km, 3),
            "osm_pct_road_60plus_mph_1000m": np.round(pct_60plus_1km, 3),
            "osm_buildings_100m": bldg_cnt_100m,
            "osm_building_area_median_100m": np.round(bldg_area_med_100m, 1),
            "osm_building_coverage_ratio_100m": np.round(bldg_cov_100m, 3),
            "osm_road_setback_median_100m": np.round(bldg_setback_med_100m, 1),
            "osm_garages_outbldgs_100m": garages_100m,
            "osm_garages_outbldgs_250m": garages_250m,
            "osm_driveways_tagged_100m": _count_within(driveway_tree, buf_100),
            "osm_service_lanes_100m": _count_within(service_lane_tree, buf_100),
            "osm_parking_lots_250m": _count_within(parking_tree, buf_250),
            "osm_parking_lots_500m": _count_within(parking_tree, buf_500),
            "osm_dist_school_m": np.round(_nearest_dist(school_tree, pc_pts), 1),
            "osm_schools_500m": _count_within(school_tree, buf_500),
            "osm_schools_1000m": _count_within(school_tree, buf_1000),
            "osm_crossings_250m": _count_within(crossing_tree, buf_250),
            "osm_crossings_500m": _count_within(crossing_tree, buf_500),
            "osm_bus_stops_250m": _count_within(bus_tree, buf_250),
            "osm_bus_stops_500m": _count_within(bus_tree, buf_500),
            "osm_dist_rail_station_m": np.round(_nearest_dist(rail_tree, pc_pts), 1),
            "osm_cycleway_km_1000m": np.round(cycleway_km_1km, 2),
            "osm_nte_venues_500m": _count_within(nte_tree, buf_500),
            "osm_nte_venues_1000m": _count_within(nte_tree, buf_1000),
            "osm_retail_commercial_500m": _count_within(retail_tree, buf_500),
            "osm_parks_playgrounds_500m": _count_within(park_tree, buf_500),
            "osm_petrol_ev_1000m": _count_within(petrol_tree, buf_1000),
        }
    ).with_columns(pl.selectors.float().fill_nan(None))
