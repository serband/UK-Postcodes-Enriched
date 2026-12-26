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
from postcode.sources.epc import build_epc_silver, download_epc
from postcode.sources.geo import _polar_from_point
from postcode.sources.onspd import _extract_area_code, _pick_col
from postcode.sources.osm import _parse_maxspeed_mph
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



