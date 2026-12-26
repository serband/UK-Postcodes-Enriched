"""Auto-generating interactive HTML Data Dictionary from the Gold Parquet table and metadata registry."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console

from postcode.config import PROJECT_ROOT, PipelineConfig
from postcode.manifest import Manifest

console = Console()


@dataclass(frozen=True)
class FieldMeta:
    category: str
    source: str
    role: str  # "model" | "sparse" | "metadata"
    perils: tuple[str, ...]  # e.g. ("Theft", "TPPD", "TPBI", "Severity", "All")
    description: str
    unit: str = ""


# Central feature dictionary — add new entries here as new Silver sources are added
FIELD_REGISTRY: dict[str, FieldMeta] = {
    # --- ONSPD Spine & Admin ---
    "postcode": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "Normalized UK unit postcode with single space (primary join key)."),
    "postcode_area": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "Leading 1–2 letter postcode area (e.g. SW)."),
    "postcode_district": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "Outward code / postcode district (e.g. SW1A). Used for hierarchical fallback."),
    "postcode_sector": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "Postcode sector (e.g. SW1A 1). Used for hierarchical fallback."),
    "is_large_user": FieldMeta("Spine & Keys", "ONSPD", "model", ("Theft", "TPPD"), "True if postcode is a Royal Mail large user (commercial/PO box rather than residential)."),
    "introduced_ym": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "Year-month (YYYYMM) the postcode was introduced by ONS (proxy for new-build estates)."),
    "easting": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "British National Grid Easting (EPSG:27700).", "m"),
    "northing": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "British National Grid Northing (EPSG:27700).", "m"),
    "grid_quality": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "OS positional quality indicator (1 = within building footprint; 8 = outer boundary)."),
    "lat": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "WGS84 latitude.", "deg"),
    "lon": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "WGS84 longitude.", "deg"),
    "country_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "ONS GSS country code (e.g. E92000001 = England)."),
    "region_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "ONS GSS region code (e.g. E12000008 = South East)."),
    "local_authority_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "ONS Local Authority District code."),
    "oa21_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "2021 Census Output Area code."),
    "lsoa21_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "2021 Lower Layer Super Output Area code (key for Census/IMD joins)."),
    "msoa21_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "2021 Middle Layer Super Output Area code."),
    "urban_rural_code": FieldMeta("Socio-Geo", "ONSPD", "model", ("Theft", "TPPD", "TPBI"), "ONS 2021 Rural/Urban classification code (e.g. UN1 = urban major conurbation)."),
    "oac21_code": FieldMeta("Socio-Geo", "ONSPD", "model", ("Theft", "TPPD"), "ONS 2021 Output Area Classification subgroup."),
    "imd_rank": FieldMeta("Socio-Geo", "ONSPD", "model", ("Theft", "TPPD"), "Within-country 2025 Index of Multiple Deprivation rank (1 = most deprived; England 1–33,755, Wales 1–1,917; null for Scotland/NI)."),
    "imd_pct_rank": FieldMeta("Socio-Geo", "ONSPD", "model", ("Theft", "TPPD"), "Within-country normalized IMD 2025 percentile rank (0.0 = most deprived, 1.0 = least deprived; comparable across England & Wales, null for Scotland/NI).", "0-1"),
    "police_force_code": FieldMeta("Spine & Keys", "ONSPD", "metadata", (), "ONS Police Force Area code (key for police.uk joins)."),
    # --- Polar & Rotated Spatial Transforms (Anti-Checkerboard for GBMs/CatBoost) ---
    "geo_dist_london_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI", "Severity"), "Radial distance from central London (Charing Cross); captures London radial pricing gradient smoothly.", "km"),
    "geo_london_bearing_deg": FieldMeta("Spatial Transforms", "Derived (Geo)", "metadata", (), "Compass bearing clockwise from North (0–360°) from central London (use sin/cos in tree models to avoid 359°->0° jump).", "deg"),
    "geo_london_bearing_sin": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Sine of bearing from central London (cyclic East–West angular component for CatBoost/GBMs).", "-1..1"),
    "geo_london_bearing_cos": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Cosine of bearing from central London (cyclic North–South angular component for CatBoost/GBMs).", "-1..1"),
    "geo_nearest_city_name": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Nearest major UK city (from 21 national hubs); categorical feature for regional effects."),
    "geo_dist_nearest_city_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Radial distance to the nearest major UK city centre.", "km"),
    "geo_nearest_city_bearing_deg": FieldMeta("Spatial Transforms", "Derived (Geo)", "metadata", (), "Compass bearing clockwise from North (0–360°) from nearest major UK city.", "deg"),
    "geo_nearest_city_bearing_sin": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Sine of bearing from nearest major UK city (cyclic East–West angular component).", "-1..1"),
    "geo_nearest_city_bearing_cos": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "Cosine of bearing from nearest major UK city (cyclic North–South angular component).", "-1..1"),
    "geo_dist_birmingham_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Birmingham city centre (national spatial triangulation).", "km"),
    "geo_dist_manchester_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Manchester city centre (national spatial triangulation).", "km"),
    "geo_dist_bristol_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Bristol city centre (national spatial triangulation).", "km"),
    "geo_dist_leeds_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Leeds city centre (national spatial triangulation).", "km"),
    "geo_dist_cardiff_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Cardiff city centre (national spatial triangulation).", "km"),
    "geo_dist_glasgow_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Glasgow city centre (national spatial triangulation).", "km"),
    "geo_dist_edinburgh_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD"), "Radial distance to Edinburgh city centre (national spatial triangulation).", "km"),
    "geo_rot30_x_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 30° (X-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    "geo_rot30_y_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 30° (Y-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    "geo_rot45_x_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 45° (X-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    "geo_rot45_y_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 45° (Y-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    "geo_rot60_x_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 60° (X-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    "geo_rot60_y_km": FieldMeta("Spatial Transforms", "Derived (Geo)", "model", ("Theft", "TPPD", "TPBI"), "BNG coordinate rotated 60° (Y-axis) to eliminate rectangular checkerboard tree splits.", "km"),
    # --- OSM Nearest Street ---
    "osm_nearest_road_name": FieldMeta("Street & Speed", "OSM", "metadata", (), "Name of the nearest public drivable road (for QA and ground-truthing)."),
    "osm_nearest_road_dist_m": FieldMeta("Street & Speed", "OSM", "model", ("Theft", "TPPD"), "Distance from postcode centroid to nearest public drivable road centerline.", "m"),
    "osm_nearest_road_class": FieldMeta("Street & Speed", "OSM", "model", ("Theft", "TPPD", "TPBI"), "Highway class of nearest public road (motorway, trunk, primary, secondary, tertiary, residential, unclassified, living_street)."),
    "osm_nearest_road_is_major": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "True if nearest public road is motorway, trunk, primary, or secondary."),
    "osm_nearest_road_maxspeed_mph": FieldMeta("Street & Speed", "OSM", "sparse", ("TPPD", "TPBI"), "Raw OSM maxspeed tag on the nearest public road (null when untagged).", "mph"),
    "osm_nearest_road_speed_est_mph": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "100% populated estimated speed limit of nearest public road (tagged -> adjacent same-class 150m -> UK statutory default).", "mph"),
    "osm_nearest_road_speed_source": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "Provenance of estimated speed limit: tagged, adjacent_same_class, uk_default_20zone, or uk_default."),
    "osm_nearest_tagged_speed_mph": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "Speed limit of the closest road that carries an explicit OSM maxspeed tag.", "mph"),
    "osm_nearest_tagged_speed_dist_m": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "Distance to the closest road with an explicit OSM maxspeed tag.", "m"),
    "osm_nearest_road_is_oneway": FieldMeta("Street & Speed", "OSM", "model", ("TPPD",), "True if nearest public road is tagged one-way."),
    "osm_nearest_road_lanes": FieldMeta("Street & Speed", "OSM", "sparse", ("TPPD",), "Raw OSM lane count on nearest public road (often untagged on residential streets)."),
    "osm_nearest_road_is_lit": FieldMeta("Street & Speed", "OSM", "sparse", ("Theft", "TPBI"), "Raw OSM street-lighting tag on nearest public road."),
    "osm_nearest_road_is_paved": FieldMeta("Street & Speed", "OSM", "sparse", ("TPPD",), "Raw OSM surface paved/unpaved flag on nearest public road."),
    "osm_nearest_road_has_sidewalk": FieldMeta("Street & Speed", "OSM", "sparse", ("TPBI",), "Raw OSM sidewalk/footway presence tag on nearest public road."),
    "osm_nearest_road_is_private": FieldMeta("Street & Speed", "OSM", "model", ("Theft", "TPPD"), "True if nearest road is tagged access=private/destination/permit (lower opportunistic theft & through-traffic)."),
    "osm_nearest_road_betweenness": FieldMeta("Topology & Geometry", "OSM", "model", ("Theft", "TPPD"), "Approximate shortest-path betweenness centrality ('rat-run score') of nearest road in the local road network (0 = dead-end/quiet).", "0-1"),
    "osm_traffic_calming_100m": FieldMeta("Street & Speed", "OSM", "model", ("TPPD", "TPBI"), "Count of speed humps, chicanes, and traffic calming features within 100m."),
    "osm_gates_100m": FieldMeta("Security & Access", "OSM", "model", ("Theft",), "Count of gates, lift-gates, and bollards within 100m (gated/restricted access proxy)."),
    "osm_cctv_250m": FieldMeta("Security & Access", "OSM", "model", ("Theft",), "Count of OSM-mapped surveillance/CCTV cameras within 250m."),
    # --- OSM Cul-de-sac, Topology & Geometry ---
    "osm_is_cul_de_sac": FieldMeta("Topology & Geometry", "OSM", "model", ("Theft", "TPPD"), "True if nearest residential/minor road has no through-route (outside road graph 2-core, turning circle, or noexit=yes)."),
    "osm_dead_end_dist_m": FieldMeta("Topology & Geometry", "OSM", "model", ("Theft", "TPPD"), "Distance to the nearest dead-end node or turning circle.", "m"),
    "osm_road_degree_mean_250m": FieldMeta("Topology & Geometry", "OSM", "model", ("Theft", "TPPD"), "Mean degree of intersection/dead-end road nodes within 250m (higher = permeable grid; lower = cul-de-sac estate)."),
    "osm_junctions_250m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Count of public road intersections (graph node degree >= 3) within 250m."),
    "osm_junctions_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Count of public road intersections (graph node degree >= 3) within 500m."),
    "osm_roundabouts_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD",), "Count of roundabouts and mini-roundabouts within 500m."),
    "osm_roundabouts_1000m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD",), "Count of roundabouts and mini-roundabouts within 1,000m."),
    "osm_traffic_signals_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Count of traffic lights within 500m."),
    "osm_traffic_signals_1000m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Count of traffic lights within 1,000m."),
    "osm_road_density_km_per_km2_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Total public road length per km² within 500m (urban density & exposure proxy).", "km/km²"),
    "osm_road_sinuosity_mean_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD",), "Mean curvature ratio (road length / straight-line chord) of roads within 500m (1.0 = straight).", "ratio"),
    "osm_road_sinuosity_max_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD",), "Maximum curvature ratio among roads within 500m (flags twisty rural lanes).", "ratio"),
    "osm_sharp_bends_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD", "TPBI"), "Count of road vertices with turning angle >= 45° (between >= 8m segments) within 500m."),
    "osm_bridges_500m": FieldMeta("Topology & Geometry", "OSM", "model", ("TPPD",), "Count of road bridge segments within 500m (pinch points & black-ice spots)."),
    "osm_pct_roads_lit_500m": FieldMeta("Street & Speed", "OSM", "sparse", ("Theft", "TPBI"), "Length-weighted share of lit roads (among lit-tagged roads) within 500m.", "0-1"),
    "osm_pct_roads_unpaved_500m": FieldMeta("Street & Speed", "OSM", "model", ("TPPD",), "Length-weighted share of unpaved/gravel roads (among surface-tagged roads) within 500m.", "0-1"),
    # --- OSM Water, Enforcement & Landuse ---
    "osm_dist_water_m": FieldMeta("Environment & Landuse", "OSM", "model", ("TPPD",), "Distance to nearest river, stream, ditch, canal, or water body (flood & winter fog/ice proxy).", "m"),
    "osm_dist_speed_camera_m": FieldMeta("Enforcement & Hazards", "OSM", "model", ("TPPD", "TPBI"), "Distance to nearest OSM-mapped speed camera (cameras mark high-collision corridors).", "m"),
    "osm_speed_cameras_2000m": FieldMeta("Enforcement & Hazards", "OSM", "model", ("TPPD", "TPBI"), "Count of speed cameras within 2,000m."),
    "osm_dist_level_crossing_m": FieldMeta("Enforcement & Hazards", "OSM", "model", ("TPPD",), "Distance to nearest railway level crossing.", "m"),
    "osm_pct_landuse_residential_500m": FieldMeta("Environment & Landuse", "OSM", "model", ("Theft", "TPPD"), "Fraction of 500m buffer covered by OSM residential landuse polygons.", "0-1"),
    "osm_pct_landuse_ind_comm_500m": FieldMeta("Environment & Landuse", "OSM", "model", ("Theft", "TPPD"), "Fraction of 500m buffer covered by industrial, commercial, or retail landuse (HGV & theft exposure).", "0-1"),
    "osm_pct_landuse_farmland_500m": FieldMeta("Environment & Landuse", "OSM", "model", ("TPPD", "TPBI"), "Fraction of 500m buffer covered by farmland, meadow, or pasture (rural driving risk).", "0-1"),
    "osm_pct_landuse_woodland_500m": FieldMeta("Environment & Landuse", "OSM", "model", ("TPPD",), "Fraction of 500m buffer covered by woodland/forest (wet leaves, fallen branches, deer strikes).", "0-1"),
    # --- OSM Escape Routes & Speed Mix ---
    "osm_dist_motorway_junction_m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("Theft",), "Distance to nearest motorway junction or motorway slip road ('getaway friction' for organised theft).", "m"),
    "osm_dist_major_road_m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("Theft", "TPPD", "TPBI"), "Distance to nearest motorway, trunk, or primary (A-) road.", "m"),
    "osm_pct_major_road_1000m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("TPPD", "TPBI"), "Share of total road length within 1km that is motorway, trunk, primary, or secondary.", "0-1"),
    "osm_pct_road_20mph_1000m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("TPPD", "TPBI"), "Length-weighted share of speed-tagged roads <= 20 mph within 1km.", "0-1"),
    "osm_pct_road_30mph_1000m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("TPPD", "TPBI"), "Length-weighted share of speed-tagged roads at 21–30 mph within 1km.", "0-1"),
    "osm_pct_road_40_50mph_1000m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("TPPD", "TPBI"), "Length-weighted share of speed-tagged roads at 31–50 mph within 1km.", "0-1"),
    "osm_pct_road_60plus_mph_1000m": FieldMeta("Escape & Speed Mix", "OSM", "model", ("TPBI", "Severity"), "Length-weighted share of speed-tagged roads >= 60 mph within 1km (high-speed severity driver).", "0-1"),
    # --- OSM Buildings, Driveways & Parking ---
    "osm_buildings_100m": FieldMeta("Property & Parking", "OSM", "model", ("Theft", "TPPD"), "Count of OSM-mapped building footprints within 100m (partial coverage; supplemented later by Overture)."),
    "osm_building_area_median_100m": FieldMeta("Property & Parking", "OSM", "sparse", ("Theft",), "Median OSM building footprint area within 100m (null where OSM buildings are unmapped).", "m²"),
    "osm_building_coverage_ratio_100m": FieldMeta("Property & Parking", "OSM", "model", ("Theft", "TPPD"), "Total OSM building footprint area divided by 100m circle area.", "0-1"),
    "osm_road_setback_median_100m": FieldMeta("Property & Parking", "OSM", "sparse", ("Theft", "TPPD"), "Median distance from OSM buildings within 100m to nearest road centerline (driveway/front-garden proxy).", "m"),
    "osm_garages_outbldgs_100m": FieldMeta("Property & Parking", "OSM", "model", ("Theft",), "Count of OSM garage-tagged buildings or small detached outbuildings (12–40 m²) within 100m."),
    "osm_garages_outbldgs_250m": FieldMeta("Property & Parking", "OSM", "model", ("Theft",), "Count of OSM garage-tagged buildings or small detached outbuildings (12–40 m²) within 250m."),
    "osm_driveways_tagged_100m": FieldMeta("Property & Parking", "OSM", "model", ("Theft",), "Count of OSM service=driveway segments within 100m."),
    "osm_service_lanes_100m": FieldMeta("Property & Parking", "OSM", "model", ("Theft", "TPPD"), "Count of non-driveway service/alley/parking-aisle segments within 100m."),
    "osm_parking_lots_250m": FieldMeta("Property & Parking", "OSM", "model", ("Theft", "TPPD"), "Count of public car parks (amenity=parking) within 250m (theft & car-park scrape hotspots)."),
    "osm_parking_lots_500m": FieldMeta("Property & Parking", "OSM", "model", ("Theft", "TPPD"), "Count of public car parks (amenity=parking) within 500m."),
    # --- OSM VRU, Transit & NTE ---
    "osm_dist_school_m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Distance to nearest school (peak-hour child pedestrian risk).", "m"),
    "osm_schools_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of schools within 500m."),
    "osm_schools_1000m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of schools within 1,000m."),
    "osm_crossings_250m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of pedestrian crossings within 250m."),
    "osm_crossings_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of pedestrian crossings within 500m."),
    "osm_bus_stops_250m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of bus stops within 250m (pedestrians stepping out around buses)."),
    "osm_bus_stops_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of bus stops within 500m."),
    "osm_dist_rail_station_m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("Theft", "TPBI"), "Distance to nearest rail, tram, or tube station (commuter parking & theft magnet).", "m"),
    "osm_cycleway_km_1000m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Total length of cycleways and cycle lanes within 1,000m.", "km"),
    "osm_nte_venues_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI", "Theft"), "Count of pubs, bars, nightclubs, and fast-food takeaways within 500m (night-time pedestrian & impaired-driving risk)."),
    "osm_nte_venues_1000m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI", "Theft"), "Count of pubs, bars, nightclubs, and fast-food takeaways within 1,000m."),
    "osm_retail_commercial_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("Theft", "TPPD", "TPBI"), "Count of shops and retail/commercial POIs within 500m."),
    "osm_parks_playgrounds_500m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("TPBI",), "Count of parks, playgrounds, and sports pitches within 500m."),
    "osm_petrol_ev_1000m": FieldMeta("VRU, Transit & NTE", "OSM", "model", ("Theft", "TPPD"), "Count of fuel and EV charging stations within 1,000m."),
    # --- HM Land Registry Price Paid Data (PPD) & Wealth Contrast ---
    "ppd_txns_5y": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "Count of standard residential (Category A) sales at the unit postcode over the rolling 5-year window (liquidity / turnover proxy)."),
    "ppd_fallback_level": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "Granularity used for credibility-adjusted price stats: postcode (>=5 txns), sector, or district."),
    "ppd_median_price": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "Credibility-adjusted 5-year median residential sale price (unit postcode -> sector -> district fallback).", "£"),
    "ppd_mean_price": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "Credibility-adjusted 5-year mean residential sale price.", "£"),
    "ppd_price_iqr": FieldMeta("Property Values", "Land Registry", "model", ("Theft",), "Interquartile range (P75 - P25) of sale prices (measures housing-stock heterogeneity).", "£"),
    "ppd_price_growth_pct": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "Percentage change in median sale price between the earlier and recent halves of the 5-year window (sector/district level).", "%"),
    "ppd_pct_detached": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "TPPD"), "Share of residential sales that are detached houses (strong off-street parking / garage proxy).", "0-1"),
    "ppd_pct_semi": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "TPPD"), "Share of residential sales that are semi-detached houses.", "0-1"),
    "ppd_pct_terraced": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "TPPD"), "Share of residential sales that are terraced houses (on-street parking & narrow-street proxy).", "0-1"),
    "ppd_pct_flat": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "TPPD"), "Share of residential sales that are flats/maisonettes.", "0-1"),
    "ppd_pct_new_build": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "TPPD"), "Share of residential sales flagged as new-build properties.", "0-1"),
    "ppd_pct_freehold": FieldMeta("Property Values", "Land Registry", "model", ("Theft",), "Share of residential sales that are freehold (vs. leasehold).", "0-1"),
    "ppd_surrounding_3km_median_price": FieldMeta("Property Values", "Land Registry", "model", ("TPPD", "Severity"), "Median residential property price across all postcodes within a 3 km driving radius (proxy for third-party vehicle fleet value).", "£"),
    "ppd_surrounding_3km_p25_price": FieldMeta("Property Values", "Land Registry", "model", ("Theft", "Severity"), "25th-percentile postcode median house price within a 3 km radius.", "£"),
    "ppd_price_ratio_vs_3km": FieldMeta("Wealth Contrast", "Land Registry", "model", ("Theft",), "Ratio of postcode median house price to surrounding 3 km median (>1 = wealthier pocket than surroundings; theft target proxy).", "ratio"),
    "imd_min_rank_3km": FieldMeta("Wealth Contrast", "ONSPD + PPD", "model", ("Theft",), "Lowest (most deprived) within-country IMD 2025 rank within a 3 km radius (England & Wales; null for Scotland/NI)."),
    "imd_contrast_vs_3km": FieldMeta("Wealth Contrast", "ONSPD + PPD", "model", ("Theft",), "Postcode IMD rank minus minimum within-country IMD rank within 3 km (England & Wales; null for Scotland/NI)."),
    # --- Overture Maps Buildings ---
    "ov_buildings_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Total building footprints within 100m (near-100% UK coverage from Overture Maps)."),
    "ov_buildings_250m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Total building footprints within 250m."),
    "ov_building_area_median_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "Severity"), "Median footprint area of main buildings (>=40 m²) within 100m (property size proxy).", "m²"),
    "ov_building_area_p75_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "Severity"), "75th-percentile footprint area of main buildings within 100m.", "m²"),
    "ov_building_area_iqr_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft",), "Interquartile range of main building footprint areas within 100m.", "m²"),
    "ov_building_coverage_ratio_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Total building footprint area divided by 100m buffer area (built-up density).", "0-1"),
    "ov_building_coverage_ratio_250m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Total building footprint area divided by 250m buffer area.", "0-1"),
    "ov_building_height_median_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Median building height within 100m (distinguishes bungalows/houses from multi-storey flats).", "m"),
    "ov_building_spacing_median_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Median gap to nearest neighbouring building within 100m (0m = terraced/semi touching; >2m = detached).", "m"),
    "ov_pct_touching_buildings_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Share of main buildings within 100m touching a neighbour (<=0.5m gap; terraced/semi-detached proxy).", "0-1"),
    "ov_outbuildings_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft",), "Count of detached small footprints (12–40 m² or class=garage) within 100m (garage/outbuilding proxy)."),
    "ov_outbuildings_250m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft",), "Count of detached small footprints (12–40 m² or class=garage) within 250m."),
    "ov_outbuilding_ratio_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft",), "Ratio of detached garages/outbuildings to main buildings within 100m.", "ratio"),
    "ov_road_setback_median_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("Theft", "TPPD"), "Median distance from main buildings within 100m to nearest public road centerline (driveway/front-garden proxy).", "m"),
    "ov_road_setback_min_100m": FieldMeta("Property & Parking", "Overture Maps", "model", ("TPPD",), "Minimum distance from main buildings within 100m to nearest public road centerline.", "m"),
    "ov_street_canyon_width_m": FieldMeta("Street & Speed", "Overture Maps", "model", ("TPPD",), "Building-to-building width across the postcode's nearest public street (narrow terraced street scrape proxy).", "m"),
    # --- OS Terrain 50 (Elevation & Slope) ---
    "terrain_elevation_m": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Elevation above sea level (bilinearly interpolated from 50m GB DTM; winter frost/snow exposure).", "m"),
    "terrain_slope_deg": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Local terrain slope gradient at the postcode (steep roads = ice, braking & roll-away risk).", "deg"),
    "terrain_slope_pct": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Local terrain gradient expressed as percentage rise/run.", "%"),
    "terrain_slope_max_250m_deg": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Steepest terrain slope within 250m of the postcode.", "deg"),
    "terrain_relief_250m_m": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Elevation range (max - min) within 250m (local hilliness).", "m"),
    "terrain_relative_elev_500m_m": FieldMeta("Terrain & Elevation", "OS Terrain 50", "model", ("TPPD",), "Postcode elevation minus 500m mean elevation (negative = valley bottom / surface-water flood & frost pocket).", "m"),
    # --- DfT STATS19 Road Traffic Collisions ---
    "s19_collisions_500m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Total recorded road traffic collisions within 500m over the last 5 years."),
    "s19_collisions_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Total recorded road traffic collisions within 1,000m over the last 5 years."),
    "s19_collisions_2000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Total recorded road traffic collisions within 2,000m over the last 5 years."),
    "s19_ksi_500m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI", "Severity"), "Killed or Seriously Injured (KSI) collisions within 500m (last 5 years)."),
    "s19_ksi_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI", "Severity"), "Killed or Seriously Injured (KSI) collisions within 1,000m (last 5 years)."),
    "s19_ksi_2000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI", "Severity"), "Killed or Seriously Injured (KSI) collisions within 2,000m (last 5 years)."),
    "s19_ksi_rate_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI", "Severity"), "Share of collisions within 1,000m that resulted in a fatal or serious injury.", "0-1"),
    "s19_multi_vehicle_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD",), "Multi-vehicle collisions (>=2 vehicles) within 1,000m (last 5 years)."),
    "s19_junction_collisions_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Collisions at or within 20m of a road junction within 1,000m (last 5 years)."),
    "s19_dark_collisions_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Collisions occurring in darkness within 1,000m (last 5 years)."),
    "s19_wet_icy_collisions_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD",), "Collisions on wet, snowy, or icy road surfaces within 1,000m (last 5 years)."),
    "s19_pedestrian_casualties_500m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI",), "Pedestrian casualties within 500m over the last 5 years."),
    "s19_pedestrian_casualties_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI",), "Pedestrian casualties within 1,000m over the last 5 years."),
    "s19_cyclist_casualties_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI",), "Pedal-cyclist casualties within 1,000m over the last 5 years."),
    "s19_vru_casualties_1000m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPBI",), "Total Vulnerable Road User casualties (pedestrians, cyclists, motorcyclists) within 1,000m (last 5 years)."),
    "s19_dist_nearest_collision_m": FieldMeta("Historical Collisions", "DfT STATS19", "model", ("TPPD", "TPBI"), "Distance to the nearest recorded STATS19 collision in the last 5 years.", "m"),
    # --- data.police.uk Crime (England, Wales & Northern Ireland; null in Scotland) ---
    "crime_vehicle_250m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded vehicle crime incidents within 250m over the latest 12 months (E/W/NI; null in Scotland)."),
    "crime_vehicle_1000m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded vehicle crime incidents within 1,000m over the latest 12 months (E/W/NI; null in Scotland)."),
    "crime_vehicle_3000m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded vehicle crime incidents within 3,000m over the latest 12 months (E/W/NI; null in Scotland)."),
    "crime_vehicle_yoy_ratio_1000m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Smoothed YoY vehicle-crime trend within 1,000m: (recent 12m + 1) / (prior 12m + 1); >1 = rising (E/W/NI; null in Scotland).", "ratio"),
    "crime_burglary_250m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded residential burglary incidents within 250m over the latest 12 months (car-key burglary proxy; E/W/NI; null in Scotland)."),
    "crime_burglary_1000m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded residential burglary incidents within 1,000m over the latest 12 months (E/W/NI; null in Scotland)."),
    "crime_burglary_3000m_12m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Recorded residential burglary incidents within 3,000m over the latest 12 months (E/W/NI; null in Scotland)."),
    "crime_burglary_yoy_ratio_1000m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Smoothed YoY burglary trend within 1,000m: (recent 12m + 1) / (prior 12m + 1); >1 = rising (E/W/NI; null in Scotland).", "ratio"),
    "crime_dist_nearest_vehicle_m": FieldMeta("Crime & Theft", "data.police.uk", "model", ("Theft",), "Distance to the nearest recorded vehicle crime in the latest 12 months (E/W/NI; null in Scotland).", "m"),
    # --- DfT AADF Traffic Flow ---
    "aadf_nearest_dist_m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "TPBI"), "Distance to the nearest DfT Annual Average Daily Flow (AADF) traffic count point.", "m"),
    "aadf_nearest_motor_vehicles": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "TPBI"), "Annual average daily motor vehicle flow at the nearest DfT traffic count point.", "veh/day"),
    "aadf_nearest_hgv_share": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "Severity"), "Share of daily motor vehicles that are HGVs/lorries at the nearest count point.", "0-1"),
    "aadf_nearest_pedal_cycles": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPBI",), "Daily pedal cyclist flow at the nearest DfT count point.", "cyc/day"),
    "aadf_nearest_motorcycles": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPBI",), "Daily two-wheeled motor vehicle flow at the nearest DfT count point.", "moto/day"),
    "aadf_count_points_1000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD",), "Number of DfT traffic count points within 1,000m (major-corridor density)."),
    "aadf_max_motor_vehicles_1000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "TPBI"), "Peak daily motor vehicle flow across count points within 1,000m (falls back to nearest count point if none within 1 km).", "veh/day"),
    "aadf_mean_motor_vehicles_1000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "TPBI"), "Mean daily motor vehicle flow across count points within 1,000m (falls back to nearest count point).", "veh/day"),
    "aadf_total_pedal_cycles_1000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPBI",), "Sum of daily pedal cyclist flows across count points within 1,000m.", "cyc/day"),
    "aadf_max_motor_vehicles_3000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "Severity"), "Peak daily motor vehicle flow across count points within a 3 km driving radius (e.g., A-road / motorway arterial exposure).", "veh/day"),
    "aadf_mean_hgv_share_3000m": FieldMeta("Traffic Volume", "DfT AADF", "model", ("TPPD", "Severity"), "Mean HGV/lorry share across count points within a 3 km driving radius.", "0-1"),
    # --- UK Domestic EPC Open Data (Great Britain: England, Wales & Scotland) ---
    "epc_certs_count": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Count of deduplicated domestic EPC certificates at the unit postcode (housing-stock coverage across GB)."),
    "epc_fallback_level": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Granularity used for credibility-adjusted EPC stats: postcode (>=3 certs), sector, district, or none."),
    "epc_pct_house": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes classified as houses (England, Wales & Scotland).", "0-1"),
    "epc_pct_bungalow": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes classified as bungalows.", "0-1"),
    "epc_pct_flat": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes classified as flats (on-street/communal parking proxy).", "0-1"),
    "epc_pct_maisonette": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes classified as maisonettes.", "0-1"),
    "epc_pct_detached": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes with detached built form (strong driveway/garage proxy).", "0-1"),
    "epc_pct_semi": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes with semi-detached built form.", "0-1"),
    "epc_pct_terraced": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes with terraced built form (on-street parking & narrow-street proxy).", "0-1"),
    "epc_floor_area_median_sqm": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "Severity"), "Median interior floor area of homes (true property size).", "m²"),
    "epc_floor_area_iqr_sqm": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft",), "Interquartile range (P75 - P25) of interior floor area.", "m²"),
    "epc_habitable_rooms_median": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "Severity"), "Median number of habitable rooms per home."),
    "epc_modal_age_band": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Most common construction era (pre_1900 through 2007_plus; proxy for Victorian terraces vs. modern driveway estates)."),
    "epc_pct_owner_occupied": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes recorded as owner-occupied.", "0-1"),
    "epc_pct_private_rented": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes recorded as private-rented.", "0-1"),
    "epc_pct_social_rented": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "TPPD"), "Share of homes recorded as social-rented.", "0-1"),
    "epc_sap_score_median": FieldMeta("Property & Parking", "EPC Open Data (GB)", "model", ("Theft", "Severity"), "Median SAP energy efficiency score (1–100; modern/renovated stock proxy).", "1-100"),
    "epc_price_per_sqm": FieldMeta("Property Values", "PPD + EPC", "model", ("Theft", "Severity"), "Median residential sale price divided by median EPC floor area (E&W only; strong affluence & value-density signal).", "£/m²"),
    # --- Environment Agency Flood Risk (England) ---
    "flood_lt_high_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Count of properties in the postcode at high long-term flood risk (>=3.3% / 1-in-30 annual chance; surface water + rivers/sea combined).", "properties"),
    "flood_lt_med_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Count of properties in the postcode at medium long-term flood risk (1%–3.3% annual chance).", "properties"),
    "flood_lt_low_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Count of properties in the postcode at low long-term flood risk (0.1%–1% annual chance).", "properties"),
    "flood_lt_any_risk": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "True if at least one property in the postcode has low, medium, or high long-term flood risk (England)."),
    "flood_lt_risk_band": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Highest long-term flood risk band present in the postcode: none, low, medium, or high."),
    "flood_gwtr_possible": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "True if Environment Agency flags groundwater flooding as possible in the postcode."),
    "flood_rofrs_high_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Properties at high risk of flooding from rivers and the sea (RoFRS; 0 where England postcode is outside RoFRS).", "properties"),
    "flood_rofrs_med_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Properties at medium risk of flooding from rivers and the sea (RoFRS).", "properties"),
    "flood_rofrs_low_props": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Properties at low risk of flooding from rivers and the sea (RoFRS).", "properties"),
    "flood_rofrs_pct_at_risk": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Fraction of properties in the postcode at low/medium/high river or sea flood risk (RoFRS).", "0-1"),
    "flood_in_warning_area": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "True if the postcode centroid lies inside an Environment Agency Flood Warning Area polygon."),
    "flood_in_alert_area": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "True if the postcode centroid lies inside an Environment Agency Flood Alert Area polygon."),
    "flood_historic_events_count": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "Number of overlapping EA Recorded Flood Outline polygons at the postcode centroid (historic events since 1946).", "events"),
    "flood_historic_within_250m": FieldMeta("Flood Risk", "EA Flood Risk", "model", ("Severity",), "True if an EA Recorded Flood Outline polygon lies within 250m of the postcode centroid."),
    # --- ONS Census 2021 (Output Area, England & Wales) ---
    "census_pop_density_per_km2": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD", "TPBI"), "2021 Census Output Area population density (residents per km²).", "people/km²"),
    "census_households_oa": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Total number of households in the postcode's 2021 Census Output Area.", "households"),
    "census_cars_per_household": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Estimated cars/vans per household in the OA (1*1car + 2*2car + 3.2*3+car / total households).", "veh/hh"),
    "census_pct_hh_no_car": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD", "TPBI"), "Share of OA households with no car or van (urban/transit proxy).", "0-1"),
    "census_pct_hh_1_car": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Share of OA households with exactly 1 car or van.", "0-1"),
    "census_pct_hh_2plus_cars": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Share of OA households with 2 or more cars or vans (off-street parking pressure / affluence proxy).", "0-1"),
    "census_pct_hh_3plus_cars": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Share of OA households with 3 or more cars or vans.", "0-1"),
    "census_pct_wfh": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPPD"), "Share of employed OA residents working mainly at or from home (daytime occupancy / reduced commute mileage).", "0-1"),
    "census_pct_commute_car": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("TPPD", "Severity"), "Share of employed OA residents commuting by driving a car or van.", "0-1"),
    "census_pct_commute_public_transit": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("Theft", "TPBI"), "Share of employed OA residents commuting by underground/tram, train, or bus.", "0-1"),
    "census_pct_commute_active": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("TPBI",), "Share of employed OA residents commuting by bicycle or on foot (local VRU exposure proxy).", "0-1"),
    "census_pct_commute_under_5km": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("TPPD", "TPBI"), "Share of employed OA residents commuting less than 5 km.", "0-1"),
    "census_pct_commute_20km_plus": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("TPPD", "Severity"), "Share of employed OA residents commuting 20 km or more (longer motorway/A-road exposure).", "0-1"),
    "census_commute_dist_est_km": FieldMeta("Census & Commuting", "ONS Census 2021", "model", ("TPPD", "Severity"), "Midpoint-weighted mean commute distance across fixed-workplace distance bands in the OA.", "km"),
    # --- DfE GIAS Schools (England) ---
    "gias_dist_nearest_school_m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Distance to the nearest open DfE-registered school (England; sharper school-run proxy than OSM points).", "m"),
    "gias_nearest_school_phase": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Phase of nearest open school: primary, secondary, all_through, nursery, post16, or special_other."),
    "gias_nearest_school_pupils": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Pupil headcount (falling back to school capacity) at the nearest open school.", "pupils"),
    "gias_dist_nearest_primary_m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Distance to the nearest open primary or all-through school (peak parent drop-off risk).", "m"),
    "gias_dist_nearest_secondary_m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Distance to the nearest open secondary or all-through school (teen pedestrian/cyclist risk).", "m"),
    "gias_schools_500m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Count of open DfE-registered schools within 500m.", "schools"),
    "gias_schools_1000m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Count of open DfE-registered schools within 1,000m.", "schools"),
    "gias_pupils_500m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Total pupil headcount/capacity across open schools within 500m.", "pupils"),
    "gias_pupils_1000m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Total pupil headcount/capacity across open schools within 1,000m.", "pupils"),
    "gias_primary_schools_1000m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Count of open primary or all-through schools within 1,000m.", "schools"),
    "gias_secondary_schools_1000m": FieldMeta("VRU, Transit & NTE", "DfE GIAS", "model", ("TPBI",), "Count of open secondary or all-through schools within 1,000m.", "schools"),
}


def _fmt_num(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 10:
            return f"{val:.1f}"
        return f"{val:.3f}".rstrip("0").rstrip(".")
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


def _summarize_column(s: pl.Series) -> str:
    non_null = s.drop_nulls()
    if non_null.len() == 0:
        return "All null"
    if s.dtype == pl.Boolean:
        t_cnt = int(non_null.sum())
        pct = 100.0 * t_cnt / non_null.len()
        return f"True: {t_cnt:,} ({pct:.1f}%)"
    if s.dtype.is_numeric():
        return f"min {_fmt_num(non_null.min())} · med {_fmt_num(non_null.median())} · max {_fmt_num(non_null.max())}"
    vc = non_null.value_counts(sort=True).head(3)
    top = ", ".join(f"{r[0]} ({r[1]})" for r in vc.iter_rows())
    return f"{non_null.n_unique():,} unique · top: {top}"


def generate_data_dictionary(
    cfg: PipelineConfig,
    manifest: Manifest,
    sample_postcode: str | None = "SW1A 1AA",
    output_path: Path | None = None,
) -> Path:
    """Build a self-contained interactive HTML data dictionary from the latest Gold Parquet."""
    gold_path = cfg.gold_dir / "postcodes_latest.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold dataset not found at {gold_path}. Run `postcode update` first.")

    df = pl.read_parquet(gold_path)
    out_path = output_path or (PROJECT_ROOT / "docs" / "data_dictionary.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick sample row (prefer SW1A 1AA if present, else first row)
    sample_df = df.filter(pl.col("postcode") == sample_postcode) if sample_postcode else df.head(1)
    if sample_df.height == 0:
        sample_df = df.head(1)
    sample_row = sample_df.to_dicts()[0]
    sample_pc_label = str(sample_row.get("postcode", "Sample"))

    rows_data: list[dict[str, Any]] = []
    categories: set[str] = set()
    sources: set[str] = set()
    n_model = n_sparse = n_meta = 0

    for col in df.columns:
        s = df[col]
        meta = FIELD_REGISTRY.get(
            col,
            FieldMeta("Uncategorized", "Unknown", "model", (), "Auto-detected column (add description to FIELD_REGISTRY)."),
        )
        categories.add(meta.category)
        sources.add(meta.source)
        if meta.role == "model":
            n_model += 1
        elif meta.role == "sparse":
            n_sparse += 1
        else:
            n_meta += 1

        null_pct = round(100.0 * s.null_count() / max(df.height, 1), 1)
        rows_data.append(
            {
                "name": col,
                "dtype": str(s.dtype),
                "category": meta.category,
                "source": meta.source,
                "role": meta.role,
                "perils": list(meta.perils),
                "unit": meta.unit,
                "description": meta.description,
                "null_pct": null_pct,
                "stats": _summarize_column(s),
                "sample": _fmt_num(sample_row.get(col)),
            }
        )

    manifest_sources = manifest.all_sources()
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    scope_label = cfg.postcode_prefix or "All UK"

    manifest_rows_html = ""
    for src_key, src_meta in manifest_sources.items():
        manifest_rows_html += (
            f"<tr><td><code>{html.escape(src_key)}</code></td>"
            f"<td>{html.escape(str(src_meta.get('title', '')))}</td>"
            f"<td><code>{html.escape(str(src_meta.get('version_id', ''))[:24])}</code></td>"
            f"<td>{html.escape(str(src_meta.get('updated_at', ''))[:19])} UTC</td></tr>"
        )

    data_json = json.dumps(rows_data)
    cat_options = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in sorted(categories))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>UK Postcode Motor Pricing — Data Dictionary</title>
<style>
  :root {{
    --bg: #0f172a;
    --surface: #1e293b;
    --surface-2: #273449;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 28px 24px 64px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 18px;
  }}
  input[type="search"], select {{
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 0.9rem;
  }}
  input[type="search"] {{ flex: 1 1 260px; }}
  .table-wrap {{
    overflow-x: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{
    background: var(--surface-2); color: var(--muted); font-size: 0.75rem;
    text-transform: uppercase; letter-spacing: 0.05em; position: sticky; top: 0;
  }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.05); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace; font-size: 0.83rem; color: #e2e8f0; }}
  .col-name {{ font-weight: 600; color: var(--accent); white-space: nowrap; }}
  .null-bar {{ width: 64px; height: 6px; background: var(--bg); border-radius: 99px; overflow: hidden; margin-top: 4px; }}
  .null-fill {{ height: 100%; background: var(--amber); }}
  .null-fill.high {{ background: var(--rose); }}
  .muted {{ color: var(--muted); font-size: 0.8rem; }}
  .section-title {{ margin: 32px 0 12px; font-size: 1.1rem; }}
  .count-label {{ color: var(--muted); font-size: 0.85rem; margin-left: auto; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>UK Postcode Motor Pricing — Data Dictionary</h1>
      <div class="subtitle">Auto-generated from <code>data/gold/postcodes_latest.parquet</code> · Scope: <strong>{html.escape(scope_label)}</strong> · Built {built_at}</div>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="label">Postcodes</div><div class="val">{df.height:,}</div></div>
    <div class="kpi"><div class="label">Total Columns</div><div class="val">{df.width}</div></div>
    <div class="kpi"><div class="label">Model-Ready</div><div class="val" style="color:var(--green)">{n_model}</div></div>
    <div class="kpi"><div class="label">Sparse Raw Tags</div><div class="val" style="color:var(--amber)">{n_sparse}</div></div>
    <div class="kpi"><div class="label">Keys / Metadata</div><div class="val" style="color:var(--muted)">{n_meta}</div></div>
    <div class="kpi"><div class="label">Data Sources</div><div class="val">{len(sources)}</div></div>
  </section>

  <section class="controls">
    <input id="search" type="search" placeholder="Search column name, description, source..." />
    <select id="catFilter">
      <option value="">All Categories</option>
      {cat_options}
    </select>
    <span class="count-label" id="visibleCount"></span>
  </section>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Column</th>
          <th>Source / Category</th>
          <th>Description</th>
          <th>Type</th>
          <th>Null %</th>
          <th>{html.escape(sample_pc_label)}</th>
          <th>Distribution ({html.escape(scope_label)})</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>

  <h2 class="section-title">Upstream Source Provenance (Bronze Manifest)</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Source Key</th><th>Release / Title</th><th>Version / ETag</th><th>Last Updated</th></tr>
      </thead>
      <tbody>{manifest_rows_html}</tbody>
    </table>
  </div>
</div>

<script>
const ROWS = {data_json};

const tbody = document.getElementById("tbody");
const searchEl = document.getElementById("search");
const catEl = document.getElementById("catFilter");
const countEl = document.getElementById("visibleCount");

function esc(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function render() {{
  const q = searchEl.value.trim().toLowerCase();
  const cat = catEl.value;
  const filtered = ROWS.filter(r => {{
    if (cat && r.category !== cat) return false;
    if (q) {{
      const hay = (r.name + " " + r.description + " " + r.category + " " + r.source).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  countEl.textContent = `Showing ${{filtered.length}} of ${{ROWS.length}} columns`;
  tbody.innerHTML = filtered.map(r => {{
    const unit = r.unit ? ` <span class="muted">(${{esc(r.unit)}})</span>` : "";
    const nullCls = r.null_pct >= 50 ? "high" : "";
    return `<tr>
      <td><code class="col-name">${{esc(r.name)}}</code>${{unit}}</td>
      <td><strong>${{esc(r.source)}}</strong><div class="muted">${{esc(r.category)}}</div></td>
      <td>${{esc(r.description)}}</td>
      <td><code>${{esc(r.dtype)}}</code></td>
      <td>${{r.null_pct.toFixed(1)}}%<div class="null-bar"><div class="null-fill ${{nullCls}}" style="width:${{Math.min(r.null_pct, 100)}}%"></div></div></td>
      <td><code>${{esc(r.sample)}}</code></td>
      <td class="muted">${{esc(r.stats)}}</td>
    </tr>`;
  }}).join("");
}}

searchEl.addEventListener("input", render);
catEl.addEventListener("change", render);
render();
</script>
</body>
</html>
"""

    out_path.write_text(html_doc, encoding="utf-8")
    console.print(f"[green]Generated HTML Data Dictionary:[/green] {out_path} ([bold]{df.width}[/bold] columns documented)")
    return out_path
