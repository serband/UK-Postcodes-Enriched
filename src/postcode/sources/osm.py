"""OpenStreetMap (Geofabrik) downloader and comprehensive motor-pricing feature extractor."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import httpx
import networkx as nx
import numpy as np
import osmium
import polars as pl
from pyproj import Transformer
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from shapely import LineString, Point, Polygon, STRtree, unary_union

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

GEOFABRIK_BASE_URL = "https://download.geofabrik.de/{region}-latest.osm.pbf"

console = Console()

PUBLIC_ROAD_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
}

DRIVABLE_HIGHWAYS = PUBLIC_ROAD_HIGHWAYS | {"service"}

MAJOR_ROAD_CLASSES = {"motorway", "trunk", "primary", "secondary"}
ESCAPE_ROAD_CLASSES = {"motorway", "trunk", "primary"}
CUL_DE_SAC_ELIGIBLE_CLASSES = {"residential", "unclassified", "living_street"}

PAVED_SURFACES = {
    "paved",
    "asphalt",
    "concrete",
    "concrete:lanes",
    "concrete:plates",
    "paving_stones",
    "sett",
    "cobblestone",
    "tarmac",
}
UNPAVED_SURFACES = {"unpaved", "gravel", "fine_gravel", "compacted", "dirt", "earth", "grass", "mud", "sand"}

NTE_AMENITIES = {"pub", "bar", "nightclub", "fast_food"}
PARK_LEISURES = {"park", "playground", "pitch", "recreation_ground", "garden"}
RAIL_VALUES = {"station", "halt", "tram_stop"}
GARAGE_BUILDINGS = {"garage", "garages", "carport"}
PRIVATE_ACCESS_VALUES = {"private", "no", "customers", "permit", "destination"}
GATE_BARRIERS = {"gate", "lift_gate", "swing_gate", "bollard"}
WATERWAY_VALUES = {"river", "stream", "canal", "ditch", "drain"}
FARMLAND_LANDUSES = {"farmland", "meadow", "farmyard", "pasture", "orchard"}
IND_COMM_LANDUSES = {"industrial", "commercial", "retail"}


def _normalize_road_class(hw: str) -> str:
    return hw.removesuffix("_link")


def _parse_maxspeed_mph(raw: str | None, road_class: str) -> float | None:
    if not raw:
        return None
    s = raw.strip().lower()
    if "national" in s or s == "gb:nsl_single":
        return 70.0 if road_class == "motorway" else 60.0
    if s == "gb:nsl_dual" or s == "gb:motorway":
        return 70.0
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    val = float(m.group(1))
    if "km" in s or "kph" in s:
        return round(val * 0.621371, 1)
    # In the UK, bare numeric maxspeed tags are in mph
    return val


def _parse_lanes(raw: str | None) -> int | None:
    if not raw:
        return None
    m = re.search(r"(\d+)", raw)
    return int(m.group(1)) if m else None


def _parse_bool_tag(raw: str | None) -> bool | None:
    if not raw:
        return None
    s = raw.strip().lower()
    if s in {"yes", "true", "1", "both", "left", "right", "separate", "24/7"}:
        return True
    if s in {"no", "false", "0", "none"}:
        return False
    return None


def download_osm_extracts(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> list[Path]:
    """Download configured Geofabrik .osm.pbf extracts if newer than manifest."""
    cfg.ensure_dirs()
    osm_dir = cfg.bronze_dir / "osm"
    osm_dir.mkdir(parents=True, exist_ok=True)

    pbf_paths: list[Path] = []
    with httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True) as client:
        for region in cfg.osm_regions:
            slug = region.rstrip("/").split("/")[-1]
            url = GEOFABRIK_BASE_URL.format(region=region)
            pbf_path = osm_dir / f"{slug}-latest.osm.pbf"
            source_key = f"osm:{slug}"

            head = client.head(url)
            head.raise_for_status()
            version_id = (head.headers.get("etag") or head.headers.get("last-modified") or "").strip('"')
            last_modified = head.headers.get("last-modified", "")

            if not force and version_id and manifest.is_up_to_date(source_key, version_id, pbf_path):
                console.print(f"[green]OSM extract up to date:[/green] {slug} ({last_modified})")
                pbf_paths.append(pbf_path)
                continue

            console.print(f"[cyan]Downloading OSM extract:[/cyan] {slug} from Geofabrik...")
            tmp_path = pbf_path.with_suffix(".pbf.part")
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
                    task = progress.add_task(pbf_path.name, total=total or None)
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))

            tmp_path.replace(pbf_path)
            manifest.record(
                source_key,
                version_id=version_id or last_modified,
                metadata={
                    "title": f"Geofabrik OSM ({slug})",
                    "region": region,
                    "last_modified": last_modified,
                    "download_url": url,
                    "file": str(pbf_path.relative_to(cfg.bronze_dir)),
                    "size_bytes": pbf_path.stat().st_size,
                },
            )
            console.print(f"[green]Saved OSM extract:[/green] {pbf_path}")
            pbf_paths.append(pbf_path)

    return pbf_paths


@dataclass
class RoadRecord:
    way_id: int
    name: str | None
    geom: LineString
    node_ids: list[int]
    raw_highway: str
    road_class: str
    maxspeed_mph: float | None
    is_oneway: bool
    lanes: int | None
    is_lit: bool | None
    is_paved: bool | None
    has_sidewalk: bool | None
    has_traffic_calming: bool
    is_noexit: bool
    is_roundabout: bool
    is_private: bool
    is_bridge: bool
    length_m: float
    sinuosity: float


class OsmFeatureCollector(osmium.SimpleHandler):
    """Single-pass bbox-clipped collector for roads, buildings, parking, and VRU/NTE POIs."""

    def __init__(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        transformer: Transformer,
    ) -> None:
        super().__init__()
        self.min_lon, self.min_lat, self.max_lon, self.max_lat = bbox_wgs84
        self.tx = transformer

        self.seen_nodes: set[int] = set()
        self.seen_ways: set[int] = set()

        self.roads: list[RoadRecord] = []
        self.driveways: list[LineString] = []
        self.service_lanes: list[LineString] = []
        self.cycleways: list[LineString] = []

        self.building_polys: list[Polygon] = []
        self.building_areas: list[float] = []
        self.building_is_garage: list[bool] = []

        # Point layers (in BNG metres)
        self.turning_circle_node_ids: set[int] = set()
        self.turning_circle_pts: list[Point] = []
        self.mini_roundabout_pts: list[Point] = []
        self.traffic_signal_pts: list[Point] = []
        self.traffic_calming_pts: list[Point] = []
        self.motorway_junction_pts: list[Point] = []
        self.crossing_pts: list[Point] = []
        self.bus_stop_pts: list[Point] = []
        self.rail_station_pts: list[Point] = []
        self.school_pts: list[Point] = []
        self.parking_pts: list[Point] = []
        self.nte_pts: list[Point] = []
        self.retail_pts: list[Point] = []
        self.park_pts: list[Point] = []
        self.petrol_ev_pts: list[Point] = []

        # New layers: security, enforcement, water, sharp bends, landuse polygons
        self.gate_pts: list[Point] = []
        self.cctv_pts: list[Point] = []
        self.speed_camera_pts: list[Point] = []
        self.level_crossing_pts: list[Point] = []
        self.sharp_bend_pts: list[Point] = []
        self.water_geoms: list[LineString | Polygon] = []

        self.lu_residential_polys: list[Polygon] = []
        self.lu_ind_comm_polys: list[Polygon] = []
        self.lu_farmland_polys: list[Polygon] = []
        self.lu_woodland_polys: list[Polygon] = []

    def _in_bbox(self, lon: float, lat: float) -> bool:
        return self.min_lon <= lon <= self.max_lon and self.min_lat <= lat <= self.max_lat

    def _project_pt(self, lon: float, lat: float) -> Point:
        e, n = self.tx.transform(lon, lat)
        return Point(e, n)

    def _classify_poi(self, tags: Any, pt: Point) -> None:
        amenity = tags.get("amenity")
        railway = tags.get("railway")
        leisure = tags.get("leisure")
        shop = tags.get("shop")
        landuse = tags.get("landuse")

        if amenity == "school":
            self.school_pts.append(pt)
        elif amenity == "parking":
            self.parking_pts.append(pt)
        elif amenity in NTE_AMENITIES:
            self.nte_pts.append(pt)
        elif amenity in {"fuel", "charging_station"}:
            self.petrol_ev_pts.append(pt)

        if railway in RAIL_VALUES:
            self.rail_station_pts.append(pt)
        if leisure in PARK_LEISURES:
            self.park_pts.append(pt)
        if shop is not None or landuse in {"retail", "commercial"}:
            self.retail_pts.append(pt)

    def node(self, n: Any) -> None:
        if not n.tags or not n.location.valid():
            return
        lon, lat = n.location.lon, n.location.lat
        if not self._in_bbox(lon, lat):
            return
        if n.id in self.seen_nodes:
            return
        self.seen_nodes.add(n.id)

        tags = n.tags
        hw = tags.get("highway")
        pt: Point | None = None

        def get_pt() -> Point:
            nonlocal pt
            if pt is None:
                pt = self._project_pt(lon, lat)
            return pt

        if hw in {"turning_circle", "turning_loop"} or tags.get("noexit") == "yes":
            self.turning_circle_node_ids.add(n.id)
            self.turning_circle_pts.append(get_pt())
        if hw == "mini_roundabout":
            self.mini_roundabout_pts.append(get_pt())
        elif hw == "traffic_signals":
            self.traffic_signal_pts.append(get_pt())
        elif hw == "motorway_junction":
            self.motorway_junction_pts.append(get_pt())
        elif hw == "crossing":
            self.crossing_pts.append(get_pt())
        elif hw == "bus_stop" or tags.get("public_transport") == "platform":
            self.bus_stop_pts.append(get_pt())
        elif hw == "speed_camera":
            self.speed_camera_pts.append(get_pt())

        if tags.get("traffic_calming"):
            self.traffic_calming_pts.append(get_pt())
        if tags.get("barrier") in GATE_BARRIERS:
            self.gate_pts.append(get_pt())
        if tags.get("man_made") == "surveillance" or tags.get("surveillance"):
            self.cctv_pts.append(get_pt())
        if tags.get("railway") == "level_crossing":
            self.level_crossing_pts.append(get_pt())

        if (
            tags.get("amenity")
            or tags.get("railway")
            or tags.get("leisure")
            or tags.get("shop")
            or tags.get("landuse")
        ):
            self._classify_poi(tags, get_pt())

    def way(self, w: Any) -> None:
        if not w.tags or len(w.nodes) < 2:
            return
        if w.id in self.seen_ways:
            return

        tags = w.tags
        hw = tags.get("highway")
        bldg = tags.get("building")
        lu = tags.get("landuse")
        nat = tags.get("natural")
        ww = tags.get("waterway")
        has_poi = bool(
            tags.get("amenity")
            or tags.get("railway")
            or tags.get("leisure")
            or tags.get("shop")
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

        # Extract valid node coordinates and check bbox overlap
        coords_ll: list[tuple[float, float]] = []
        node_ids: list[int] = []
        any_in_bbox = False
        for nd in w.nodes:
            if not nd.location.valid():
                continue
            lon, lat = nd.location.lon, nd.location.lat
            if not any_in_bbox and self._in_bbox(lon, lat):
                any_in_bbox = True
            coords_ll.append((lon, lat))
            node_ids.append(nd.ref)

        if not any_in_bbox or len(coords_ll) < 2:
            return

        self.seen_ways.add(w.id)

        lons = [c[0] for c in coords_ll]
        lats = [c[1] for c in coords_ll]
        es, ns = self.tx.transform(lons, lats)
        coords_bng = list(zip(es, ns))

        # 1. Cycleways
        if is_cycle:
            self.cycleways.append(LineString(coords_bng))

        # 2. Public drivable streets vs. service lanes / private driveways
        if hw in DRIVABLE_HIGHWAYS:
            line = LineString(coords_bng)
            if hw == "service":
                if tags.get("service") == "driveway":
                    self.driveways.append(line)
                else:
                    self.service_lanes.append(line)
            else:
                road_class = _normalize_road_class(hw)
                length_m = float(line.length)
                dx = coords_bng[-1][0] - coords_bng[0][0]
                dy = coords_bng[-1][1] - coords_bng[0][1]
                chord = math.hypot(dx, dy)
                sinuosity = (length_m / chord) if chord >= 5.0 else 1.0
                # Cap extreme loop sinuosity
                sinuosity = min(sinuosity, 5.0)

                surf = (tags.get("surface") or "").strip().lower()
                if surf in PAVED_SURFACES:
                    is_paved: bool | None = True
                elif surf in UNPAVED_SURFACES:
                    is_paved = False
                else:
                    is_paved = None

                is_roundabout = tags.get("junction") in {"roundabout", "circular"}
                is_private = (tags.get("access") or "").strip().lower() in PRIVATE_ACCESS_VALUES
                is_bridge = (tags.get("bridge") or "").strip().lower() not in {"", "no", "false"}

                # Detect sharp bends (>45 deg turn between >=8m segments) on non-roundabout public roads
                if not is_roundabout and len(coords_bng) >= 3:
                    for p0, p1, p2 in zip(coords_bng[:-2], coords_bng[1:-1], coords_bng[2:]):
                        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
                        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
                        l1 = math.hypot(v1x, v1y)
                        l2 = math.hypot(v2x, v2y)
                        if l1 >= 8.0 and l2 >= 8.0:
                            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                            if math.degrees(math.acos(cos_a)) >= 45.0:
                                self.sharp_bend_pts.append(Point(p1))

                self.roads.append(
                    RoadRecord(
                        way_id=w.id,
                        name=(tags.get("name") or "").strip() or None,
                        geom=line,
                        node_ids=node_ids,
                        raw_highway=hw,
                        road_class=road_class,
                        maxspeed_mph=_parse_maxspeed_mph(tags.get("maxspeed"), road_class),
                        is_oneway=tags.get("oneway") in {"yes", "1", "-1", "true"},
                        lanes=_parse_lanes(tags.get("lanes")),
                        is_lit=_parse_bool_tag(tags.get("lit")),
                        is_paved=is_paved,
                        has_sidewalk=_parse_bool_tag(tags.get("sidewalk")),
                        has_traffic_calming=bool(tags.get("traffic_calming")),
                        is_noexit=tags.get("noexit") == "yes",
                        is_roundabout=is_roundabout,
                        is_private=is_private,
                        is_bridge=is_bridge,
                        length_m=length_m,
                        sinuosity=sinuosity,
                    )
                )

        # 3. Buildings (closed polygons)
        if bldg and bldg != "no" and len(coords_bng) >= 4 and node_ids[0] == node_ids[-1]:
            poly = Polygon(coords_bng)
            if poly.is_valid and poly.area >= 4.0:
                self.building_polys.append(poly)
                self.building_areas.append(float(poly.area))
                self.building_is_garage.append(bldg.lower() in GARAGE_BUILDINGS)

        # 4. Area POIs (schools, parks, parking lots, retail, pubs, stations)
        is_closed_poly = len(coords_bng) >= 4 and node_ids[0] == node_ids[-1]
        poly_cache: Polygon | None = None

        def get_poly() -> Polygon | None:
            nonlocal poly_cache
            if not is_closed_poly:
                return None
            if poly_cache is None:
                p = Polygon(coords_bng)
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_valid and not p.is_empty and p.area >= 10.0:
                    poly_cache = p
            return poly_cache

        if has_poi:
            geom = get_poly() or LineString(coords_bng)
            self._classify_poi(tags, geom.centroid)

        # 5. Water features
        if is_water:
            if nat == "water" and is_closed_poly:
                p = get_poly()
                if p is not None:
                    self.water_geoms.append(p)
            else:
                self.water_geoms.append(LineString(coords_bng))

        # 6. Landuse / woodland polygons
        if is_landuse and is_closed_poly:
            p = get_poly()
            if p is not None:
                if lu == "residential":
                    self.lu_residential_polys.append(p)
                elif lu in IND_COMM_LANDUSES:
                    self.lu_ind_comm_polys.append(p)
                elif lu in FARMLAND_LANDUSES:
                    self.lu_farmland_polys.append(p)
                elif lu == "forest" or nat in {"wood", "forest"}:
                    self.lu_woodland_polys.append(p)


def _count_within(tree: STRtree | None, buffers: list[Polygon]) -> np.ndarray:
    n = len(buffers)
    if tree is None or len(tree.geometries) == 0:
        return np.zeros(n, dtype=np.int32)
    idx_buf, _ = tree.query(buffers, predicate="intersects")
    return np.bincount(idx_buf, minlength=n).astype(np.int32)


def _nearest_dist(tree: STRtree | None, pts: list[Point]) -> np.ndarray:
    n = len(pts)
    if tree is None or len(tree.geometries) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    nearest_idx = tree.nearest(pts)
    geoms = tree.geometries
    return np.array([pts[i].distance(geoms[nearest_idx[i]]) for i in range(n)], dtype=np.float64)


def _area_share_within(polys: list[Polygon], buffers: list[Polygon], buf_area: float) -> np.ndarray:
    """Fraction of each buffer's area covered by the union of intersecting polygons."""
    n = len(buffers)
    out = np.zeros(n, dtype=np.float64)
    if not polys:
        return out
    tree = STRtree(polys)
    idx_buf, idx_poly = tree.query(buffers, predicate="intersects")
    if len(idx_buf) == 0:
        return out
    order = np.argsort(idx_buf)
    idx_buf_s, idx_poly_s = idx_buf[order], idx_poly[order]
    splits = np.flatnonzero(np.diff(idx_buf_s)) + 1
    for g_buf, g_poly in zip(np.split(idx_buf_s, splits), np.split(idx_poly_s, splits)):
        b_i = int(g_buf[0])
        b = buffers[b_i]
        clipped = [polys[int(p_i)].intersection(b) for p_i in g_poly]
        union_geom = unary_union(clipped)
        out[b_i] = min(float(union_geom.area) / buf_area, 1.0)
    return out


def build_osm_silver(cfg: PipelineConfig, pbf_paths: list[Path]) -> Path:
    """Extract comprehensive road, topology, building, and POI features from OSM for all ONSPD postcodes."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    spine = pl.read_parquet(onspd_path, columns=["postcode", "easting", "northing", "urban_rural_code"])
    n_pc = spine.height
    eastings = spine["easting"].to_numpy()
    northings = spine["northing"].to_numpy()
    urban_rural_codes = spine["urban_rural_code"].to_list()
    pc_pts = [Point(float(e), float(n)) for e, n in zip(eastings, northings)]

    # Compute padded BNG bounding box -> WGS84 bbox for fast OSM clipping
    pad = float(cfg.bbox_pad_m)
    min_e, max_e = float(eastings.min()) - pad, float(eastings.max()) + pad
    min_n, max_n = float(northings.min()) - pad, float(northings.max()) + pad

    bng_to_wgs = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    wgs_to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    corners_lon, corners_lat = bng_to_wgs.transform(
        [min_e, max_e, min_e, max_e],
        [min_n, min_n, max_n, max_n],
    )
    bbox_wgs84 = (min(corners_lon), min(corners_lat), max(corners_lon), max(corners_lat))

    collector = OsmFeatureCollector(bbox_wgs84, wgs_to_bng)
    for pbf in pbf_paths:
        console.print(f"[cyan]Parsing OSM extract:[/cyan] {pbf.name} (clipped to postcode bbox +{cfg.bbox_pad_m}m)...")
        collector.apply_file(str(pbf), locations=True)

    console.print(
        f"[green]Extracted OSM primitives:[/green] "
        f"{len(collector.roads):,} roads, {len(collector.building_polys):,} buildings, "
        f"{len(collector.driveways):,} driveways, {len(collector.school_pts):,} schools, "
        f"{len(collector.bus_stop_pts):,} bus stops, {len(collector.nte_pts):,} NTE venues"
    )

    # --- 1. Road Graph Topology (Junctions, Dead-Ends, 2-Core Cul-de-sac Detection) ---
    G = nx.Graph()
    node_coords: dict[int, tuple[float, float]] = {}
    for road in collector.roads:
        coords = list(road.geom.coords)
        nids = road.node_ids
        for nid, xy in zip(nids, coords):
            if nid not in node_coords:
                node_coords[nid] = xy
        for u, v in zip(nids[:-1], nids[1:]):
            if u != v:
                G.add_edge(u, v)

    # Nodes within 100m of the clip boundary shouldn't be treated as real dead-ends
    edge_margin = 100.0
    def _is_near_clip_edge(xy: tuple[float, float]) -> bool:
        return (
            xy[0] <= min_e + edge_margin
            or xy[0] >= max_e - edge_margin
            or xy[1] <= min_n + edge_margin
            or xy[1] >= max_n - edge_margin
        )

    # 2-core contains all nodes on loops/through-routes; nodes outside 2-core are dead-end trees / cul-de-sacs
    core2_nodes = set(nx.k_core(G, k=2).nodes()) if G.number_of_nodes() > 0 else set()

    # Contracted road graph (way endpoints only, weighted by road length) for fast betweenness ("rat-run") centrality
    G_ways = nx.Graph()
    for road in collector.roads:
        u, v = road.node_ids[0], road.node_ids[-1]
        if u != v:
            w_len = max(road.length_m, 1.0)
            if G_ways.has_edge(u, v):
                if w_len < G_ways[u][v]["weight"]:
                    G_ways[u][v]["weight"] = w_len
            else:
                G_ways.add_edge(u, v, weight=w_len)
    if G_ways.number_of_nodes() > 2:
        k_sample = min(200, G_ways.number_of_nodes())
        node_betweenness = nx.betweenness_centrality(G_ways, k=k_sample, weight="weight", normalized=True, seed=42)
    else:
        node_betweenness = {}
    road_betweenness = np.array(
        [
            max(node_betweenness.get(r.node_ids[0], 0.0), node_betweenness.get(r.node_ids[-1], 0.0))
            for r in collector.roads
        ],
        dtype=np.float64,
    )

    junction_pts: list[Point] = []
    dead_end_pts: list[Point] = list(collector.turning_circle_pts)
    graph_node_pts: list[Point] = []
    graph_node_degrees: list[int] = []

    for nid, deg in G.degree():
        xy = node_coords.get(nid)
        if xy is None:
            continue
        pt = Point(xy)
        if deg >= 3:
            junction_pts.append(pt)
            graph_node_pts.append(pt)
            graph_node_degrees.append(deg)
        elif deg == 1 and not _is_near_clip_edge(xy):
            dead_end_pts.append(pt)
            graph_node_pts.append(pt)
            graph_node_degrees.append(deg)

    # Mark each road way as cul-de-sac if residential/minor and has an endpoint outside the 2-core (not clipped)
    road_is_cul_de_sac = np.zeros(len(collector.roads), dtype=bool)
    for idx, road in enumerate(collector.roads):
        if road.road_class not in CUL_DE_SAC_ELIGIBLE_CLASSES or road.is_roundabout:
            continue
        if road.is_noexit:
            road_is_cul_de_sac[idx] = True
            continue
        endpoints = [road.node_ids[0], road.node_ids[-1]]
        for ep in endpoints:
            xy = node_coords.get(ep)
            if xy is not None and not _is_near_clip_edge(xy):
                if ep in collector.turning_circle_node_ids or ep not in core2_nodes:
                    road_is_cul_de_sac[idx] = True
                    break

    # --- 2. Build Spatial Indexes (STRtree) ---
    road_geoms = [r.geom for r in collector.roads]
    road_tree = STRtree(road_geoms) if road_geoms else None

    tagged_speed_roads = [r for r in collector.roads if r.maxspeed_mph is not None]
    tagged_speed_geoms = [r.geom for r in tagged_speed_roads]
    tagged_speed_tree = STRtree(tagged_speed_geoms) if tagged_speed_geoms else None

    escape_geoms = [r.geom for r in collector.roads if r.road_class in ESCAPE_ROAD_CLASSES]
    escape_tree = STRtree(escape_geoms) if escape_geoms else None

    mway_link_geoms = [r.geom for r in collector.roads if r.raw_highway == "motorway_link"]
    mway_jct_geoms = collector.motorway_junction_pts + mway_link_geoms
    mway_jct_tree = STRtree(mway_jct_geoms) if mway_jct_geoms else None

    roundabout_geoms = [r.geom for r in collector.roads if r.is_roundabout] + collector.mini_roundabout_pts
    roundabout_tree = STRtree(roundabout_geoms) if roundabout_geoms else None

    calming_geoms = [r.geom for r in collector.roads if r.has_traffic_calming] + collector.traffic_calming_pts
    calming_tree = STRtree(calming_geoms) if calming_geoms else None

    junction_tree = STRtree(junction_pts) if junction_pts else None
    dead_end_tree = STRtree(dead_end_pts) if dead_end_pts else None
    graph_node_tree = STRtree(graph_node_pts) if graph_node_pts else None
    signal_tree = STRtree(collector.traffic_signal_pts) if collector.traffic_signal_pts else None
    driveway_tree = STRtree(collector.driveways) if collector.driveways else None
    service_lane_tree = STRtree(collector.service_lanes) if collector.service_lanes else None
    cycleway_tree = STRtree(collector.cycleways) if collector.cycleways else None
    bldg_tree = STRtree(collector.building_polys) if collector.building_polys else None

    crossing_tree = STRtree(collector.crossing_pts) if collector.crossing_pts else None
    bus_tree = STRtree(collector.bus_stop_pts) if collector.bus_stop_pts else None
    rail_tree = STRtree(collector.rail_station_pts) if collector.rail_station_pts else None
    school_tree = STRtree(collector.school_pts) if collector.school_pts else None
    parking_tree = STRtree(collector.parking_pts) if collector.parking_pts else None
    nte_tree = STRtree(collector.nte_pts) if collector.nte_pts else None
    retail_tree = STRtree(collector.retail_pts) if collector.retail_pts else None
    park_tree = STRtree(collector.park_pts) if collector.park_pts else None
    petrol_tree = STRtree(collector.petrol_ev_pts) if collector.petrol_ev_pts else None

    gate_tree = STRtree(collector.gate_pts) if collector.gate_pts else None
    cctv_tree = STRtree(collector.cctv_pts) if collector.cctv_pts else None
    speed_cam_tree = STRtree(collector.speed_camera_pts) if collector.speed_camera_pts else None
    level_cross_tree = STRtree(collector.level_crossing_pts) if collector.level_crossing_pts else None
    sharp_bend_tree = STRtree(collector.sharp_bend_pts) if collector.sharp_bend_pts else None
    water_tree = STRtree(collector.water_geoms) if collector.water_geoms else None
    bridge_geoms = [r.geom for r in collector.roads if r.is_bridge]
    bridge_tree = STRtree(bridge_geoms) if bridge_geoms else None

    # Pre-compute building-to-nearest-road setback distance (driveway / front-garden proxy)
    bldg_areas_arr = np.array(collector.building_areas, dtype=np.float64)
    bldg_is_garage_arr = np.array(collector.building_is_garage, dtype=bool)
    bldg_is_small_outbldg = (bldg_areas_arr >= 12.0) & (bldg_areas_arr <= 40.0)
    bldg_garage_proxy = bldg_is_garage_arr | bldg_is_small_outbldg

    if collector.building_polys and road_tree is not None:
        bldg_centroids = [p.centroid for p in collector.building_polys]
        bldg_nearest_road_idx = road_tree.nearest(bldg_centroids)
        bldg_setback_m = np.array(
            [
                collector.building_polys[i].distance(road_geoms[bldg_nearest_road_idx[i]])
                for i in range(len(collector.building_polys))
            ],
            dtype=np.float64,
        )
    else:
        bldg_setback_m = np.array([], dtype=np.float64)

    # --- 3. Concentric Buffers for All Postcodes ---
    buf_100 = [pt.buffer(100.0) for pt in pc_pts]
    buf_250 = [pt.buffer(250.0) for pt in pc_pts]
    buf_500 = [pt.buffer(500.0) for pt in pc_pts]
    buf_1000 = [pt.buffer(1000.0) for pt in pc_pts]
    buf_2000 = [pt.buffer(2000.0) for pt in pc_pts]

    # --- 4. Nearest Road & Speed-Limit Estimation ---
    nearest_road_idx = road_tree.nearest(pc_pts) if road_tree is not None else np.zeros(n_pc, dtype=int)
    nearest_road_dist_m = np.array(
        [pc_pts[i].distance(road_geoms[nearest_road_idx[i]]) for i in range(n_pc)],
        dtype=np.float64,
    )
    nearest_roads = [collector.roads[i] for i in nearest_road_idx]

    # Nearest road with an explicit maxspeed tag in OSM
    if tagged_speed_tree is not None:
        nearest_ts_idx = tagged_speed_tree.nearest(pc_pts)
        nearest_ts_mph = np.array([tagged_speed_roads[i].maxspeed_mph for i in nearest_ts_idx], dtype=np.float64)
        nearest_ts_dist_m = np.array(
            [pc_pts[i].distance(tagged_speed_geoms[nearest_ts_idx[i]]) for i in range(n_pc)],
            dtype=np.float64,
        )
    else:
        nearest_ts_mph = np.full(n_pc, np.nan, dtype=np.float64)
        nearest_ts_dist_m = np.full(n_pc, np.nan, dtype=np.float64)

    # --- 5. Road Network Density, Sinuosity, Lighting/Surface, Speed Mix & Graph Permeability ---
    road_density_500m = np.zeros(n_pc, dtype=np.float64)
    sinuosity_mean_500m = np.full(n_pc, np.nan, dtype=np.float64)
    sinuosity_max_500m = np.full(n_pc, np.nan, dtype=np.float64)
    pct_lit_500m = np.full(n_pc, np.nan, dtype=np.float64)
    pct_unpaved_500m = np.full(n_pc, np.nan, dtype=np.float64)
    if road_tree is not None:
        idx_pc, idx_rd = road_tree.query(buf_500, predicate="intersects")
        # Group road indices per postcode
        order = np.argsort(idx_pc)
        idx_pc_s, idx_rd_s = idx_pc[order], idx_rd[order]
        splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
        groups_pc = np.split(idx_pc_s, splits) if len(idx_pc_s) else []
        groups_rd = np.split(idx_rd_s, splits) if len(idx_rd_s) else []
        area_500_km2 = math.pi * (0.5**2)
        for g_pc, g_rd in zip(groups_pc, groups_rd):
            p_i = int(g_pc[0])
            b = buf_500[p_i]
            total_len_m = 0.0
            lit_tagged = lit_yes = 0.0
            surf_tagged = surf_unpaved = 0.0
            sin_vals: list[float] = []
            for r_i in g_rd:
                r = collector.roads[int(r_i)]
                inter_len = r.geom.intersection(b).length
                if inter_len > 0:
                    total_len_m += inter_len
                    sin_vals.append(r.sinuosity)
                    if r.is_lit is not None:
                        lit_tagged += inter_len
                        if r.is_lit:
                            lit_yes += inter_len
                    if r.is_paved is not None:
                        surf_tagged += inter_len
                        if not r.is_paved:
                            surf_unpaved += inter_len
            road_density_500m[p_i] = (total_len_m / 1000.0) / area_500_km2
            if sin_vals:
                sinuosity_mean_500m[p_i] = float(np.mean(sin_vals))
                sinuosity_max_500m[p_i] = float(np.max(sin_vals))
            if lit_tagged > 0:
                pct_lit_500m[p_i] = lit_yes / lit_tagged
            if surf_tagged > 0:
                pct_unpaved_500m[p_i] = surf_unpaved / surf_tagged

    # Land-use area shares within 500m
    area_500_m2 = math.pi * (500.0**2)
    pct_lu_res_500m = _area_share_within(collector.lu_residential_polys, buf_500, area_500_m2)
    pct_lu_ind_500m = _area_share_within(collector.lu_ind_comm_polys, buf_500, area_500_m2)
    pct_lu_farm_500m = _area_share_within(collector.lu_farmland_polys, buf_500, area_500_m2)
    pct_lu_wood_500m = _area_share_within(collector.lu_woodland_polys, buf_500, area_500_m2)

    # 1km speed-limit mix & major-road share
    pct_20_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_30_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_40_50_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_60plus_1km = np.full(n_pc, np.nan, dtype=np.float64)
    pct_major_1km = np.zeros(n_pc, dtype=np.float64)

    if road_tree is not None:
        idx_pc, idx_rd = road_tree.query(buf_1000, predicate="intersects")
        order = np.argsort(idx_pc)
        idx_pc_s, idx_rd_s = idx_pc[order], idx_rd[order]
        splits = np.flatnonzero(np.diff(idx_pc_s)) + 1
        groups_pc = np.split(idx_pc_s, splits) if len(idx_pc_s) else []
        groups_rd = np.split(idx_rd_s, splits) if len(idx_rd_s) else []
        for g_pc, g_rd in zip(groups_pc, groups_rd):
            p_i = int(g_pc[0])
            b = buf_1000[p_i]
            tot_len = 0.0
            maj_len = 0.0
            spd_tot = 0.0
            s20 = s30 = s40_50 = s60p = 0.0
            for r_i in g_rd:
                r = collector.roads[int(r_i)]
                inter_len = r.geom.intersection(b).length
                if inter_len <= 0:
                    continue
                tot_len += inter_len
                if r.road_class in MAJOR_ROAD_CLASSES:
                    maj_len += inter_len
                if r.maxspeed_mph is not None:
                    spd_tot += inter_len
                    if r.maxspeed_mph <= 20:
                        s20 += inter_len
                    elif r.maxspeed_mph <= 30:
                        s30 += inter_len
                    elif r.maxspeed_mph <= 50:
                        s40_50 += inter_len
                    else:
                        s60p += inter_len
            if tot_len > 0:
                pct_major_1km[p_i] = maj_len / tot_len
            if spd_tot > 0:
                pct_20_1km[p_i] = s20 / spd_tot
                pct_30_1km[p_i] = s30 / spd_tot
                pct_40_50_1km[p_i] = s40_50 / spd_tot
                pct_60plus_1km[p_i] = s60p / spd_tot

    # Graph permeability: mean node degree (junctions + dead-ends) within 250m
    road_degree_mean_250m = np.full(n_pc, np.nan, dtype=np.float64)
    if graph_node_tree is not None:
        deg_arr = np.array(graph_node_degrees, dtype=np.float64)
        idx_pc, idx_nd = graph_node_tree.query(buf_250, predicate="intersects")
        if len(idx_pc):
            deg_sums = np.bincount(idx_pc, weights=deg_arr[idx_nd], minlength=n_pc)
            deg_cnts = np.bincount(idx_pc, minlength=n_pc)
            mask = deg_cnts > 0
            road_degree_mean_250m[mask] = deg_sums[mask] / deg_cnts[mask]

    # Cycleway length within 1km
    cycleway_km_1km = np.zeros(n_pc, dtype=np.float64)
    if cycleway_tree is not None:
        idx_pc, idx_cw = cycleway_tree.query(buf_1000, predicate="intersects")
        for p_i, c_i in zip(idx_pc, idx_cw):
            cycleway_km_1km[p_i] += collector.cycleways[int(c_i)].intersection(buf_1000[int(p_i)]).length / 1000.0

    # --- 5b. Estimated Speed Limit for Nearest Road (100% populated: tagged -> adjacent same-class -> UK default) ---
    buf_150 = [pt.buffer(150.0) for pt in pc_pts]
    adj_same_class_speed: dict[int, float] = {}
    if tagged_speed_tree is not None:
        idx_pc_ts, idx_ts = tagged_speed_tree.query(buf_150, predicate="intersects")
        # Pick the closest tagged road of the same road_class within 150m
        best_dist: dict[int, float] = {}
        for p_i, t_i in zip(idx_pc_ts, idx_ts):
            p_i_int = int(p_i)
            cand = tagged_speed_roads[int(t_i)]
            if cand.road_class == nearest_roads[p_i_int].road_class and cand.maxspeed_mph is not None:
                d = pc_pts[p_i_int].distance(cand.geom)
                if p_i_int not in best_dist or d < best_dist[p_i_int]:
                    best_dist[p_i_int] = d
                    adj_same_class_speed[p_i_int] = cand.maxspeed_mph

    speed_est_mph: list[float] = []
    speed_est_source: list[str] = []
    for i, r in enumerate(nearest_roads):
        if r.maxspeed_mph is not None:
            speed_est_mph.append(r.maxspeed_mph)
            speed_est_source.append("tagged")
        elif i in adj_same_class_speed:
            speed_est_mph.append(adj_same_class_speed[i])
            speed_est_source.append("adjacent_same_class")
        else:
            ur = (urban_rural_codes[i] or "").upper()
            is_rural = ur.startswith(("R", "D", "E", "F"))
            if r.road_class == "motorway":
                speed_est_mph.append(70.0)
                speed_est_source.append("uk_default")
            elif r.road_class in {"residential", "living_street"}:
                if not np.isnan(pct_20_1km[i]) and pct_20_1km[i] >= 0.5:
                    speed_est_mph.append(20.0)
                    speed_est_source.append("uk_default_20zone")
                else:
                    speed_est_mph.append(30.0)
                    speed_est_source.append("uk_default")
            elif r.road_class in {"trunk", "primary", "secondary", "tertiary", "unclassified"}:
                speed_est_mph.append(60.0 if is_rural else 30.0)
                speed_est_source.append("uk_default")
            else:
                speed_est_mph.append(30.0)
                speed_est_source.append("uk_default")

    # --- 6. Building Footprint, Garage & Road-Setback Features (100m & 250m) ---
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
                areas = bldg_areas_arr[g_bl]
                bldg_area_med_100m[p_i] = float(np.median(areas))
                bldg_cov_100m[p_i] = min(float(np.sum(areas)) / area_100_m2, 1.0)
                bldg_setback_med_100m[p_i] = float(np.median(bldg_setback_m[g_bl]))
                garages_100m[p_i] = int(np.sum(bldg_garage_proxy[g_bl]))

        idx_pc2, idx_bl2 = bldg_tree.query(buf_250, predicate="intersects")
        if len(idx_pc2):
            garages_250m = np.bincount(
                idx_pc2, weights=bldg_garage_proxy[idx_bl2].astype(np.int32), minlength=n_pc
            ).astype(np.int32)

    # --- 7. Assemble Polars DataFrame & Save Silver Parquet ---
    df = pl.DataFrame(
        {
            "postcode": spine["postcode"],
            # Nearest street
            "osm_nearest_road_name": [r.name for r in nearest_roads],
            "osm_nearest_road_dist_m": np.round(nearest_road_dist_m, 1),
            "osm_nearest_road_class": [r.road_class for r in nearest_roads],
            "osm_nearest_road_is_major": [r.road_class in MAJOR_ROAD_CLASSES for r in nearest_roads],
            "osm_nearest_road_maxspeed_mph": [r.maxspeed_mph for r in nearest_roads],
            "osm_nearest_road_speed_est_mph": speed_est_mph,
            "osm_nearest_road_speed_source": speed_est_source,
            "osm_nearest_tagged_speed_mph": nearest_ts_mph,
            "osm_nearest_tagged_speed_dist_m": np.round(nearest_ts_dist_m, 1),
            "osm_nearest_road_is_oneway": [r.is_oneway for r in nearest_roads],
            "osm_nearest_road_lanes": [r.lanes for r in nearest_roads],
            "osm_nearest_road_is_lit": [r.is_lit for r in nearest_roads],
            "osm_nearest_road_is_paved": [r.is_paved for r in nearest_roads],
            "osm_nearest_road_has_sidewalk": [r.has_sidewalk for r in nearest_roads],
            "osm_nearest_road_is_private": [r.is_private for r in nearest_roads],
            "osm_nearest_road_betweenness": np.round(road_betweenness[nearest_road_idx], 5),
            "osm_traffic_calming_100m": _count_within(calming_tree, buf_100),
            "osm_gates_100m": _count_within(gate_tree, buf_100),
            "osm_cctv_250m": _count_within(cctv_tree, buf_250),
            # Cul-de-sac, topology & road geometry
            "osm_is_cul_de_sac": [bool(road_is_cul_de_sac[i]) for i in nearest_road_idx],
            "osm_dead_end_dist_m": np.round(_nearest_dist(dead_end_tree, pc_pts), 1),
            "osm_road_degree_mean_250m": np.round(road_degree_mean_250m, 2),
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
            # Water, enforcement & land-use environment
            "osm_dist_water_m": np.round(_nearest_dist(water_tree, pc_pts), 1),
            "osm_dist_speed_camera_m": np.round(_nearest_dist(speed_cam_tree, pc_pts), 1),
            "osm_speed_cameras_2000m": _count_within(speed_cam_tree, buf_2000),
            "osm_dist_level_crossing_m": np.round(_nearest_dist(level_cross_tree, pc_pts), 1),
            "osm_pct_landuse_residential_500m": np.round(pct_lu_res_500m, 3),
            "osm_pct_landuse_ind_comm_500m": np.round(pct_lu_ind_500m, 3),
            "osm_pct_landuse_farmland_500m": np.round(pct_lu_farm_500m, 3),
            "osm_pct_landuse_woodland_500m": np.round(pct_lu_wood_500m, 3),
            # Escape routes & speed environment
            "osm_dist_motorway_junction_m": np.round(_nearest_dist(mway_jct_tree, pc_pts), 1),
            "osm_dist_major_road_m": np.round(_nearest_dist(escape_tree, pc_pts), 1),
            "osm_pct_major_road_1000m": np.round(pct_major_1km, 3),
            "osm_pct_road_20mph_1000m": np.round(pct_20_1km, 3),
            "osm_pct_road_30mph_1000m": np.round(pct_30_1km, 3),
            "osm_pct_road_40_50mph_1000m": np.round(pct_40_50_1km, 3),
            "osm_pct_road_60plus_mph_1000m": np.round(pct_60plus_1km, 3),
            # Physical property, driveways, garages & parking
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
            # VRU, transit & Night-Time Economy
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

    silver_path = cfg.silver_dir / "osm.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver OSM features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features)"
    )
    return silver_path


def run_osm(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    pbf_paths = download_osm_extracts(cfg, manifest, force=force)
    onspd_path = cfg.silver_dir / "onspd.parquet"
    n_pc = pl.scan_parquet(onspd_path).select(pl.len()).collect().item() if onspd_path.exists() else 0
    if cfg.postcode_prefix is None or n_pc > 20_000:
        from postcode.sources.osm_tiled import build_osm_silver_tiled

        return build_osm_silver_tiled(cfg, manifest, pbf_paths, force=force)
    return build_osm_silver(cfg, pbf_paths)
