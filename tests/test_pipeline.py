"""Offline unit and integration tests for the UK Postcode motor pricing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from postcode.assemble import assemble_gold
from postcode.config import PipelineConfig, load_config
from postcode.dictionary import generate_data_dictionary
from postcode.manifest import Manifest
from postcode.sources.census import build_census_silver
from postcode.sources.epc import build_epc_silver, download_epc
from postcode.sources.flood import build_flood_silver
from postcode.sources.geo import _polar_from_point
from postcode.sources.onspd import _extract_area_code, _pick_col, build_onspd_silver
from postcode.sources.osm import _parse_maxspeed_mph
from postcode.sources.police import build_police_silver
from postcode.sources.ppd import build_ppd_silver
from postcode.sources.schools import build_schools_silver
from postcode.sources.terrain import _bng_to_10km_tile, _parse_asc_grid
from postcode.validate import validate_gold_table


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.crs == "EPSG:27700"
    assert cfg.active_only is True
    assert cfg.ppd_rolling_years >= 1


def test_manifest_roundtrip(tmp_path: Path) -> None:
    m = Manifest(tmp_path)
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"hello")

    assert not m.is_up_to_date("onspd", "v1", sample_file)
    m.record("onspd", "v1", {"title": "Test Release"})
    assert m.is_up_to_date("onspd", "v1", sample_file)
    assert not m.is_up_to_date("onspd", "v2", sample_file)

    # Reload from disk
    m2 = Manifest(tmp_path)
    assert m2.is_up_to_date("onspd", "v1", sample_file)


def test_onspd_helpers() -> None:
    assert _extract_area_code("SW1A") == "SW"
    assert _extract_area_code("sw1a") == "SW"
    assert _extract_area_code("M1") == "M"

    header = {"pcds", "east1m", "north1m", "lad24cd", "lad26cd", "imd20ind", "imd25ind"}
    assert _pick_col(header, ["oslaua"], regex=r"lad\d{2}cd") == "lad26cd"
    assert _pick_col(header, [], regex=r"imd\d{2}ind") == "imd25ind"


def test_osm_speed_parser() -> None:
    assert _parse_maxspeed_mph("30 mph", "residential") == 30.0
    assert _parse_maxspeed_mph("20", "residential") == 20.0
    assert _parse_maxspeed_mph("national", "motorway") == 70.0
    assert _parse_maxspeed_mph("national", "primary") == 60.0
    assert _parse_maxspeed_mph("50 km/h", "residential") == pytest.approx(31.1, abs=0.1)
    assert _parse_maxspeed_mph(None, "residential") is None


def test_bng_10km_tile_and_asc_parser() -> None:
    # SW1A 1AA (E ~529090, N ~179645) lies in OS 10km tile TQ27
    assert _bng_to_10km_tile(52, 17) == "TQ27"
    assert _bng_to_10km_tile(54, 16) == "TQ46"

    asc = """ncols 2
nrows 2
xllcorner 530000
yllcorner 150000
cellsize 50
NODATA_value -9999
100.0 110.0
120.0 -9999
"""
    xll, yll, cell, arr = _parse_asc_grid(asc)
    assert (xll, yll, cell) == (530000.0, 150000.0, 50.0)
    assert arr.shape == (2, 2)
    assert arr[0, 0] == 100.0
    assert np.isnan(arr[1, 1])


def test_gold_assembly_validation_and_docs(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        postcode_prefix="SW1A",
        active_only=True,
        require_coordinates=True,
        bronze_dir=tmp_path / "bronze",
        silver_dir=tmp_path / "silver",
        gold_dir=tmp_path / "gold",
        crs="EPSG:27700",
        bbox_pad_m=5000,
        buffers_m={"immediate": 100, "driving_zone": 3000},
        osm_regions=[],
        ppd_rolling_years=5,
        ppd_min_txns=5,
    )
    cfg.ensure_dirs()
    manifest = Manifest(cfg.bronze_dir)
    manifest.record("onspd", "test-v1", {"title": "Test ONSPD"})

    # Create a minimal valid Silver ONSPD spine
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "SW1A 2AA"],
            "postcode_area": ["SW", "SW"],
            "postcode_district": ["SW1A", "SW1A"],
            "postcode_sector": ["SW1A 1", "SW1A 2"],
            "is_large_user": [False, False],
            "easting": [529090.0, 530047.0],
            "northing": [179645.0, 179948.0],
            "lat": [51.50101, 51.50354],
            "lon": [-0.141563, -0.127695],
            "imd_rank": [24593, 21000],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    gold_path = assemble_gold(cfg, manifest, export_csv=True)
    assert gold_path.exists()
    assert (cfg.gold_dir / "postcodes_latest.csv").exists()

    report = validate_gold_table(gold_path)
    assert report.passed

    html_path = generate_data_dictionary(cfg, manifest, sample_postcode="SW1A 1AA", output_path=tmp_path / "dict.html")
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "SW1A 1AA" in content
    assert "imd_rank" in content


def test_validation_catches_duplicate_postcode(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.parquet"
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "SW1A 1AA"],
            "easting": [529090.0, 529090.0],
            "northing": [179645.0, 179645.0],
            "lat": [51.50101, 51.50101],
            "lon": [-0.141563, -0.141563],
        }
    ).write_parquet(bad_path)

    report = validate_gold_table(bad_path)
    assert not report.passed
    assert any(c.name == "primary_key" and c.status == "FAIL" for c in report.checks)


def test_polar_transforms() -> None:
    # Point 10 km due East of (500000, 200000) -> dist=10 km, bearing=90 deg, sin=1, cos=0
    dist, deg, sin_b, cos_b = _polar_from_point(np.array([510000.0]), np.array([200000.0]), 500000.0, 200000.0)
    assert dist[0] == pytest.approx(10.0)
    assert deg[0] == pytest.approx(90.0)
    assert sin_b[0] == pytest.approx(1.0)
    assert cos_b[0] == pytest.approx(0.0, abs=1e-9)


def test_epc_silver_builder(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        postcode_prefix="SW1A",
        active_only=True,
        require_coordinates=True,
        bronze_dir=tmp_path / "bronze",
        silver_dir=tmp_path / "silver",
        gold_dir=tmp_path / "gold",
        crs="EPSG:27700",
        bbox_pad_m=5000,
        buffers_m={"immediate": 100, "driving_zone": 3000},
        osm_regions=[],
        ppd_rolling_years=5,
        ppd_min_txns=5,
    )
    cfg.ensure_dirs()

    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "SW1A 1AB"],
            "postcode_area": ["SW", "SW"],
            "postcode_district": ["SW1A", "SW1A"],
            "postcode_sector": ["SW1A 1", "SW1A 1"],
            "is_large_user": [False, False],
            "easting": [529090.0, 529200.0],
            "northing": [179645.0, 179700.0],
            "lat": [51.50101, 51.5015],
            "lon": [-0.141563, -0.140],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "SW1A 1AB"],
            "ppd_median_price": [500000.0, 400000.0],
        }
    ).write_parquet(cfg.silver_dir / "ppd.parquet")

    epc_csv = cfg.bronze_dir / "epc" / "sample_domestic.csv"
    epc_csv.parent.mkdir(parents=True, exist_ok=True)
    epc_csv.write_text(
        "\n".join(
            [
                "LMK_KEY,UPRN,POSTCODE,ADDRESS1,LODGEMENT_DATE,PROPERTY_TYPE,BUILT_FORM,TOTAL_FLOOR_AREA,NUMBER_HABITABLE_ROOMS,CONSTRUCTION_AGE_BAND,TENURE,CURRENT_ENERGY_EFFICIENCY",
                # Older duplicate for UPRN 1001 (should be ignored in favour of 2025 cert)
                "k1,1001,SW1A 1AA,1 Spur Road,2018-01-01,Flat,Mid-Terrace,50,2,England and Wales: before 1900,Rented (private),40",
                "k2,1001,SW1A 1AA,1 Spur Road,2025-05-01,House,Detached,100,5,England and Wales: 1930-1949,Owner-occupied,70",
                "k3,1002,SW1A 1AA,2 Spur Road,2024-03-01,House,Detached,120,6,England and Wales: 1930-1949,Owner-occupied,75",
                "k4,1003,SW1A 1AA,3 Spur Road,2023-06-01,Flat,Mid-Terrace,80,3,England and Wales: 2007 onwards,Rented (private),82",
                "k5,2001,SW1A 1AB,10 Main Rd,2024-02-01,Bungalow,Semi-Detached,90,4,England and Wales: 1950-1966,Owner-occupied,65",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = build_epc_silver(cfg, epc_csv, min_certs=3)
    df = pl.read_parquet(out_path)
    assert df.height == 2
    assert df.width == 19  # postcode + 18 features

    r_1aa = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    assert r_1aa["epc_certs_count"] == 3  # deduplicated UPRN 1001
    assert r_1aa["epc_fallback_level"] == "postcode"
    assert r_1aa["epc_pct_house"] == pytest.approx(0.667, abs=0.002)
    assert r_1aa["epc_pct_flat"] == pytest.approx(0.333, abs=0.002)
    assert r_1aa["epc_pct_detached"] == pytest.approx(0.667, abs=0.002)
    assert r_1aa["epc_pct_terraced"] == pytest.approx(0.333, abs=0.002)
    assert r_1aa["epc_floor_area_median_sqm"] == pytest.approx(100.0)
    assert r_1aa["epc_modal_age_band"] == "1930_1949"
    assert r_1aa["epc_price_per_sqm"] == pytest.approx(5000.0)

    r_1ab = df.filter(pl.col("postcode") == "SW1A 1AB").to_dicts()[0]
    assert r_1ab["epc_certs_count"] == 1
    assert r_1ab["epc_fallback_level"] == "sector"

    # Ensure assembled Gold table passes validation gate
    manifest = Manifest(cfg.bronze_dir)
    manifest.record("onspd", "v1", {"title": "Test ONSPD"})
    gold_path = assemble_gold(cfg, manifest)
    report = validate_gold_table(gold_path)
    assert report.passed


def test_epc_local_dropin_takes_precedence_over_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPC_API_TOKEN", "dummy-token-should-not-be-used")
    cfg = PipelineConfig(
        postcode_prefix="SW1A",
        active_only=True,
        require_coordinates=True,
        bronze_dir=tmp_path / "bronze",
        silver_dir=tmp_path / "silver",
        gold_dir=tmp_path / "gold",
        crs="EPSG:27700",
        bbox_pad_m=5000,
        buffers_m={"immediate": 100, "driving_zone": 3000},
        osm_regions=[],
        ppd_rolling_years=5,
        ppd_min_txns=5,
    )
    cfg.ensure_dirs()
    epc_dir = cfg.bronze_dir / "epc"
    epc_dir.mkdir(parents=True, exist_ok=True)
    dropin = epc_dir / "all-domestic-certificates.zip"
    dropin.write_bytes(b"fake-zip-content")

    manifest = Manifest(cfg.bronze_dir)
    resolved = download_epc(cfg, manifest, force=False)
    assert resolved == dropin
    entry = manifest.get("epc_domestic")
    assert entry is not None
    assert entry["version_id"].startswith("local:all-domestic-certificates.zip:")


def _make_test_cfg(tmp_path: Path, postcode_prefix: str | None = "SW1A") -> PipelineConfig:
    cfg = PipelineConfig(
        postcode_prefix=postcode_prefix,
        active_only=True,
        require_coordinates=True,
        bronze_dir=tmp_path / "bronze",
        silver_dir=tmp_path / "silver",
        gold_dir=tmp_path / "gold",
        crs="EPSG:27700",
        bbox_pad_m=5000,
        buffers_m={"immediate": 100, "driving_zone": 3000},
        osm_regions=[],
        ppd_rolling_years=5,
        ppd_min_txns=5,
    )
    cfg.ensure_dirs()
    return cfg


def test_census_silver_builder(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "EH1 1AA"],
            "oa21_code": ["E00000001", "S00000001"],
            "easting": [529090.0, 325800.0],
            "northing": [179645.0, 673500.0],
            "lat": [51.50101, 55.9486],
            "lon": [-0.141563, -3.1889],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    cdir = cfg.bronze_dir / "census"
    cdir.mkdir(parents=True, exist_ok=True)
    ts006 = cdir / "ts006-oa.csv"
    ts006.write_text(
        "date,geography,geography code,Population Density: Persons per square kilometre; measures: Value\n"
        "2021,E00000001,E00000001,5000.5\n",
        encoding="utf-8",
    )
    ts045 = cdir / "ts045-oa.csv"
    ts045.write_text(
        "date,geography,geography code,Number of cars or vans: Total: All households,Number of cars or vans: No cars or vans in household,Number of cars or vans: 1 car or van in household,Number of cars or vans: 2 cars or vans in household,Number of cars or vans: 3 or more cars or vans in household\n"
        "2021,E00000001,E00000001,100,20,50,20,10\n",
        encoding="utf-8",
    )
    ts061 = cdir / "ts061-oa.csv"
    ts061.write_text(
        '"date","geography","geography code","Method of travel to workplace: Total: All usual residents","Method of travel to workplace: Work mainly at or from home","Method of travel to workplace: Underground, metro, light rail, tram","Method of travel to workplace: Train","Method of travel to workplace: Bus, minibus or coach","Method of travel to workplace: Driving a car or van","Method of travel to workplace: Bicycle","Method of travel to workplace: On foot"\n'
        "2021,E00000001,E00000001,100,30,10,10,5,25,5,15\n",
        encoding="utf-8",
    )
    ts058 = cdir / "ts058-oa.csv"
    ts058.write_text(
        "date,geography,geography code,Distance travelled to work: Total: All usual residents,Distance travelled to work: Less than 2km,Distance travelled to work: 2km to less than 5km,Distance travelled to work: 5km to less than 10km,Distance travelled to work: 10km to less than 20km,Distance travelled to work: 20km to less than 30km,Distance travelled to work: 30km to less than 40km,Distance travelled to work: 40km to less than 60km,Distance travelled to work: 60km and over\n"
        "2021,E00000001,E00000001,100,10,20,10,10,5,5,0,0\n",
        encoding="utf-8",
    )

    out_path = build_census_silver(cfg, {"ts006": ts006, "ts045": ts045, "ts061": ts061, "ts058": ts058})
    df = pl.read_parquet(out_path)
    assert df.height == 2
    assert df.width == 15

    eng = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    assert eng["census_pop_density_per_km2"] == pytest.approx(5000.5)
    assert eng["census_households_oa"] == 100
    assert eng["census_cars_per_household"] == pytest.approx(1.22)
    assert eng["census_pct_hh_no_car"] == pytest.approx(0.2)
    assert eng["census_pct_hh_2plus_cars"] == pytest.approx(0.3)
    assert eng["census_pct_commute_public_transit"] == pytest.approx(0.25)
    assert eng["census_pct_commute_active"] == pytest.approx(0.20)
    assert eng["census_pct_commute_under_5km"] == pytest.approx(0.30)
    assert eng["census_pct_commute_20km_plus"] == pytest.approx(0.10)

    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    assert scot["census_households_oa"] is None
    assert scot["census_pop_density_per_km2"] is None
    assert scot["census_pct_hh_no_car"] is None
    assert scot["census_pct_wfh"] is None
    assert scot["census_pct_commute_car"] is None


def test_schools_silver_builder(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "EH1 1AA"],
            "country_code": ["E92000001", "S92000003"],
            "easting": [529090.0, 325800.0],
            "northing": [179645.0, 673500.0],
            "lat": [51.50101, 55.9486],
            "lon": [-0.141563, -3.1889],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    gias_csv = cfg.bronze_dir / "schools" / "edubasealldata.csv"
    gias_csv.parent.mkdir(parents=True, exist_ok=True)
    gias_csv.write_text(
        "\n".join(
            [
                '"URN","EstablishmentStatus (code)","EstablishmentStatus (name)","PhaseOfEducation (name)","NumberOfPupils","SchoolCapacity","Easting","Northing","Postcode"',
                '"1","1","Open","Primary","300","320","529290","179645","SW1A 1AB"',
                '"2","1","Open","Secondary","","900","529890","179645","SW1A 2AA"',
                '"3","2","Closed","Primary","500","500","529090","179645","SW1A 1AA"',
            ]
        )
        + "\n",
        encoding="cp1252",
    )

    out_path = build_schools_silver(cfg, gias_csv)
    df = pl.read_parquet(out_path)
    assert df.height == 2
    assert df.width == 12

    eng = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    assert eng["gias_dist_nearest_school_m"] == pytest.approx(200.0)
    assert eng["gias_nearest_school_phase"] == "primary"
    assert eng["gias_nearest_school_pupils"] == pytest.approx(300.0)
    assert eng["gias_dist_nearest_secondary_m"] == pytest.approx(800.0)
    assert eng["gias_schools_500m"] == 1
    assert eng["gias_schools_1000m"] == 2
    assert eng["gias_pupils_1000m"] == pytest.approx(1200.0)  # 300 + fallback capacity 900
    assert eng["gias_primary_schools_1000m"] == 1
    assert eng["gias_secondary_schools_1000m"] == 1

    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    assert scot["gias_dist_nearest_school_m"] is None
    assert scot["gias_schools_1000m"] is None


def test_flood_silver_builder(tmp_path: Path) -> None:
    import duckdb

    cfg = _make_test_cfg(tmp_path)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "SW1A 2AA", "EH1 1AA"],
            "country_code": ["E92000001", "E92000001", "S92000003"],
            "easting": [529090.0, 529500.0, 325800.0],
            "northing": [179645.0, 179645.0, 673500.0],
            "lat": [51.50101, 51.50101, 55.9486],
            "lon": [-0.141563, -0.1356, -3.1889],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    fdir = cfg.bronze_dir / "flood"
    fdir.mkdir(parents=True, exist_ok=True)
    pc_risk = fdir / "Postcodes_Risk_Assessment_All.csv"
    pc_risk.write_text(
        "Postcode,HIGH_CNT,MED_CNT,LOW_CNT,GWTR_RISK\n"
        "SW1A 1AA,2,1,0,Possible\n"
        "SW1A 2AA,0,0,0,Unlikely\n",
        encoding="utf-8",
    )
    rofrs = fdir / "RoFRS_Postcodes_AtRisk.csv"
    rofrs.write_text(
        "PC,cntpc,TOT_CNT_Low,TOT_CNT_Medium,TOT_CNT_High\n"
        "SW1A 1AA,10,1,2,2\n"
        "SW1A 1*,100,10,0,0\n",
        encoding="utf-8",
    )

    def _write_poly_gpkg(path: Path, wkt: str) -> None:
        con = duckdb.connect()
        try:
            con.execute("INSTALL spatial; LOAD spatial;")
            con.execute(
                f"COPY (SELECT 1 AS id, ST_GeomFromText('{wkt}') AS geom) TO '{path.as_posix()}' WITH (FORMAT GDAL, DRIVER 'GPKG');"
            )
        finally:
            con.close()

    warn_gpkg = fdir / "warn.gpkg"
    alert_gpkg = fdir / "alert.gpkg"
    hist_gpkg = fdir / "hist.gpkg"
    # Box covering SW1A 1AA (529090, 179645) but not SW1A 2AA (529500, 179645)
    ring_1aa = "(529000 179500, 529200 179500, 529200 179800, 529000 179800, 529000 179500)"
    # Box 150m east of SW1A 2AA (outside intersects, inside dwithin 250m)
    ring_near = "(529600 179500, 529700 179500, 529700 179800, 529600 179800, 529600 179500)"
    _write_poly_gpkg(warn_gpkg, f"POLYGON({ring_1aa})")
    _write_poly_gpkg(alert_gpkg, f"POLYGON({ring_1aa})")
    _write_poly_gpkg(hist_gpkg, f"MULTIPOLYGON(({ring_1aa}), ({ring_near}))")

    out_path = build_flood_silver(
        cfg,
        {
            "postcodes_risk": pc_risk,
            "rofrs_postcodes": rofrs,
            "warning_areas": warn_gpkg,
            "alert_areas": alert_gpkg,
            "recorded_outlines": hist_gpkg,
        },
    )
    df = pl.read_parquet(out_path)
    assert df.height == 3
    assert df.width == 15

    r1 = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    assert r1["flood_lt_high_props"] == 2
    assert r1["flood_lt_any_risk"] is True
    assert r1["flood_lt_risk_band"] == "high"
    assert r1["flood_gwtr_possible"] is True
    assert r1["flood_rofrs_pct_at_risk"] == pytest.approx(0.5)
    assert r1["flood_in_warning_area"] is True
    assert r1["flood_in_alert_area"] is True
    assert r1["flood_historic_events_count"] == 1
    assert r1["flood_historic_within_250m"] is True

    r2 = df.filter(pl.col("postcode") == "SW1A 2AA").to_dicts()[0]
    assert r2["flood_lt_any_risk"] is False
    assert r2["flood_lt_risk_band"] == "none"
    assert r2["flood_rofrs_high_props"] == 0  # 0-filled for England outside RoFRS
    assert r2["flood_rofrs_pct_at_risk"] == pytest.approx(0.0)
    assert r2["flood_in_warning_area"] is False
    assert r2["flood_historic_events_count"] == 0
    assert r2["flood_historic_within_250m"] is True

    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    assert scot["flood_lt_high_props"] is None
    assert scot["flood_rofrs_high_props"] is None
    assert scot["flood_in_warning_area"] is None
    assert scot["flood_historic_events_count"] is None


def test_epc_ew_plus_scotland_merge(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "EH1 1AA"],
            "postcode_area": ["SW", "EH"],
            "postcode_district": ["SW1A", "EH1"],
            "postcode_sector": ["SW1A 1", "EH1 1"],
            "is_large_user": [False, False],
            "easting": [529090.0, 325800.0],
            "northing": [179645.0, 673500.0],
            "lat": [51.50101, 55.9486],
            "lon": [-0.141563, -3.1889],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    ew_csv = cfg.bronze_dir / "epc" / "ew.csv"
    ew_csv.parent.mkdir(parents=True, exist_ok=True)
    ew_csv.write_text(
        "LMK_KEY,UPRN,POSTCODE,ADDRESS1,LODGEMENT_DATE,PROPERTY_TYPE,BUILT_FORM,TOTAL_FLOOR_AREA,NUMBER_HABITABLE_ROOMS,CONSTRUCTION_AGE_BAND,TENURE,CURRENT_ENERGY_EFFICIENCY\n"
        "k1,1001,SW1A 1AA,1 Main St,2025-01-01,House,Detached,120,5,England and Wales: 1930-1949,Owner-occupied,72\n",
        encoding="utf-8",
    )

    scot_csv = cfg.bronze_dir / "epc" / "scotland_extracted" / "2026.csv"
    scot_csv.parent.mkdir(parents=True, exist_ok=True)
    scot_csv.write_text(
        "REPORT_REFERENCE_NUMBER,OSG_REFERENCE_NUMBER,POSTCODE,ADDRESS1,LODGEMENT_DATE,PROPERTY_TYPE,BUILT_FORM,TOTAL_FLOOR_AREA,NUMBER_HABITABLE_ROOMS,CONSTRUCTION_AGE_BAND,TENURE,CURRENT_ENERGY_EFFICIENCY\n"
        "r0,id,Postcode,Address,Date,Property Type,Built Form,Floor Area,Rooms,Part 1 Construction Age Band,Tenure,Rating\n"
        "r1,2001,EH1 1AA,1 High St,2024-01-01,Flat,Mid-Terrace,65,3,before 1919,rented (private),60\n"
        "r2,2001,EH1 1AA,1 High St,2026-05-01,Flat,Mid-Terrace,68,3,before 1919,owner-occupied,74\n",
        encoding="utf-8",
    )

    out_path = build_epc_silver(cfg, ew_csv, scot_source_path=scot_csv, min_certs=1)
    df = pl.read_parquet(out_path)
    assert df.height == 2

    eng = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    assert eng["epc_certs_count"] == 1
    assert eng["epc_pct_detached"] == pytest.approx(1.0)
    assert eng["epc_modal_age_band"] == "1930_1949"

    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    assert scot["epc_certs_count"] == 1  # deduplicated OSG 2001
    assert scot["epc_pct_flat"] == pytest.approx(1.0)
    assert scot["epc_pct_owner_occupied"] == pytest.approx(1.0)
    assert scot["epc_floor_area_median_sqm"] == pytest.approx(68.0)
    assert scot["epc_modal_age_band"] == "pre_1900"
    assert scot["epc_sap_score_median"] == pytest.approx(74.0)


def test_onspd_ni_bng_and_imd_normalization(tmp_path: Path) -> None:
    import zipfile

    cfg = _make_test_cfg(tmp_path, postcode_prefix=None)
    zip_path = cfg.bronze_dir / "onspd" / "test_onspd.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    csv_text = (
        "pcds,dointr,doterm,usrtypind,east1m,north1m,gridind,lat,long,ctry26cd,rgn26cd,lad26cd,oa21cd,lsoa21cd,msoa21cd,ruc21ind,oac21ind,imd25ind,pfa23cd\n"
        "SW1A 1AA,198001,,0,529090,179645,1,51.50101,-0.141563,E92000001,E12000007,E09000033,E00000001,E01000001,E02000001,UN1,1a1,1,E23000001\n"
        "SW1A 2AA,198001,,0,530047,179948,1,51.50354,-0.127695,E92000001,E12000007,E09000033,E00000002,E01000002,E02000001,UN1,1a1,101,E23000001\n"
        "CF10 1AA,198001,,0,318200,176500,1,51.4816,-3.1791,W92000004,W99999999,W06000015,W00000001,W01000001,W02000001,UN1,1a1,51,W15000003\n"
        "EH1 1AA,198001,,0,325800,673500,1,55.9486,-3.1889,S92000003,S99999999,S12000036,S00000001,S01000001,S02000001,UN1,1a1,0,S23000009\n"
        "BT1 1AA,198001,,0,334316,374675,1,54.602438,-5.93012,N92000002,N99999999,N09000003,N00000001,N01000001,N02000001,,1a1,0,N23000001\n"
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Data/ONSPD_TEST_UK.csv", csv_text)

    out_path = build_onspd_silver(cfg, zip_path)
    df = pl.read_parquet(out_path)
    assert df.height == 5

    bt = df.filter(pl.col("postcode") == "BT1 1AA").to_dicts()[0]
    assert bt["easting"] < 200_000.0  # Projected to BNG (NOT Wirral 334316)
    assert bt["northing"] > 500_000.0  # Belfast BNG N ~530k (NOT Wirral 374675)
    assert bt["imd_rank"] is None
    assert bt["imd_pct_rank"] is None

    eh = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    assert eh["imd_rank"] is None
    assert eh["imd_pct_rank"] is None

    s1 = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    s2 = df.filter(pl.col("postcode") == "SW1A 2AA").to_dicts()[0]
    assert s1["imd_pct_rank"] == pytest.approx(0.0)
    assert s2["imd_pct_rank"] == pytest.approx(1.0)


def test_police_masks_scotland_keeps_ni(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "EH1 1AA", "BT1 1AA"],
            "country_code": ["E92000001", "S92000003", "N92000002"],
            "easting": [529090.0, 325800.0, 146000.0],
            "northing": [179645.0, 673500.0, 530000.0],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    months = [f"2026-{m:02d}" for m in range(12, 0, -1)] + [f"2025-{m:02d}" for m in range(12, 0, -1)]
    bronze = cfg.bronze_dir / "police" / "police_uk.parquet"
    bronze.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "category": ["vehicle-crime", "burglary"],
            "month": [months[0], months[0]],
            "lat": [51.50101, 54.602438],
            "lon": [-0.141563, -5.93012],
        }
    ).write_parquet(bronze)

    out_path = build_police_silver(cfg, bronze, months)
    df = pl.read_parquet(out_path)
    eng = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    ni = df.filter(pl.col("postcode") == "BT1 1AA").to_dicts()[0]

    assert eng["crime_vehicle_1000m_12m"] == 1
    assert scot["crime_vehicle_1000m_12m"] is None
    assert scot["crime_dist_nearest_vehicle_m"] is None
    assert scot["crime_vehicle_yoy_ratio_1000m"] is None
    assert ni["crime_burglary_3000m_12m"] == 1


def test_ppd_masks_non_ew(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path, postcode_prefix=None)
    pl.DataFrame(
        {
            "postcode": ["SW1A 1AA", "CF10 1AA", "EH1 1AA", "BT1 1AA"],
            "postcode_sector": ["SW1A 1", "CF10 1", "EH1 1", "BT1 1"],
            "postcode_district": ["SW1A", "CF10", "EH1", "BT1"],
            "country_code": ["E92000001", "W92000004", "S92000003", "N92000002"],
            "easting": [529090.0, 318200.0, 325800.0, 146000.0],
            "northing": [179645.0, 176500.0, 673500.0, 530000.0],
            "imd_rank": [25000, 1000, None, None],
        }
    ).write_parquet(cfg.silver_dir / "onspd.parquet")

    ppd_csv = cfg.bronze_dir / "ppd" / "pp-2026.csv"
    ppd_csv.parent.mkdir(parents=True, exist_ok=True)
    # 16 columns (0-indexed: price=01, date=02, postcode=03, prop_type=04, old_new=05, duration=06, cat=14)
    ppd_csv.write_text(
        '"id1","500000","2026-01-01 00:00","SW1A 1AA","D","N","F","","","","","","","","A","A"\n'
        '"id2","250000","2026-01-02 00:00","CF10 1AA","S","N","F","","","","","","","","A","A"\n',
        encoding="utf-8",
    )

    out_path = build_ppd_silver(cfg, [ppd_csv])
    df = pl.read_parquet(out_path)
    eng = df.filter(pl.col("postcode") == "SW1A 1AA").to_dicts()[0]
    wal = df.filter(pl.col("postcode") == "CF10 1AA").to_dicts()[0]
    scot = df.filter(pl.col("postcode") == "EH1 1AA").to_dicts()[0]
    ni = df.filter(pl.col("postcode") == "BT1 1AA").to_dicts()[0]

    assert eng["ppd_median_price"] == pytest.approx(500000.0)
    assert eng["imd_min_rank_3km"] == pytest.approx(25000.0)
    assert wal["ppd_median_price"] == pytest.approx(250000.0)
    assert wal["imd_min_rank_3km"] == pytest.approx(1000.0)
    assert scot["ppd_txns_5y"] is None
    assert scot["ppd_fallback_level"] is None
    assert scot["ppd_median_price"] is None
    assert scot["imd_min_rank_3km"] is None
    assert ni["ppd_txns_5y"] is None
    assert ni["imd_contrast_vs_3km"] is None



