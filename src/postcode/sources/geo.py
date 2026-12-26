"""Deterministic polar coordinate & rotated spatial transforms (anti-checkerboard features for GBMs/CatBoost)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
from rich.console import Console

from postcode.config import PipelineConfig
from postcode.manifest import Manifest

console = Console()

# Major UK cities in British National Grid (EPSG:27700, metres)
# Covers England, Wales, Scotland, and Northern Ireland (Belfast projected onto BNG)
UK_MAJOR_CITIES: dict[str, tuple[float, float]] = {
    "london": (530034.0, 180381.0),       # Charing Cross
    "birmingham": (406900.0, 286900.0),
    "manchester": (383900.0, 398100.0),
    "leeds": (430100.0, 433600.0),
    "liverpool": (334500.0, 390500.0),
    "bristol": (358900.0, 173000.0),
    "sheffield": (435400.0, 387300.0),
    "newcastle": (424800.0, 564200.0),
    "nottingham": (457300.0, 339900.0),
    "leicester": (458700.0, 304500.0),
    "southampton": (442000.0, 112000.0),
    "brighton": (531000.0, 104500.0),
    "reading": (471600.0, 173400.0),
    "oxford": (451300.0, 206200.0),
    "cambridge": (544900.0, 258400.0),
    "coventry": (433500.0, 279000.0),
    "cardiff": (318200.0, 176500.0),
    "glasgow": (259000.0, 665300.0),
    "edinburgh": (325500.0, 673800.0),
    "aberdeen": (394100.0, 806300.0),
    "belfast": (146000.0, 530000.0),
}

# Key national anchor hubs for explicit radial distance columns
ANCHOR_HUBS = ["birmingham", "manchester", "bristol", "leeds", "cardiff", "glasgow", "edinburgh"]

# BNG centre reference for rotated axes (approx centre of GB)
_GB_REF_E = 400_000.0
_GB_REF_N = 300_000.0


def _polar_from_point(
    easting: np.ndarray,
    northing: np.ndarray,
    ref_e: float,
    ref_n: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dist_km, bearing_deg, sin_bearing, cos_bearing) from (ref_e, ref_n) to each postcode.

    Bearing is measured clockwise from North (0°=N, 90°=E, 180°=S, 270°=W).
    sin/cos encoding avoids the 359° -> 0° discontinuity for tree models.
    """
    de = easting - ref_e
    dn = northing - ref_n
    dist_km = np.hypot(de, dn) / 1000.0
    rad = np.arctan2(de, dn)  # 0 = North, +pi/2 = East
    deg = np.degrees(rad) % 360.0
    return dist_km, deg, np.sin(rad), np.cos(rad)


def build_geo_silver(cfg: PipelineConfig) -> Path:
    """Compute polar coordinates from major UK cities and rotated BNG axes for smooth GBM splits."""
    onspd_path = cfg.silver_dir / "onspd.parquet"
    if not onspd_path.exists():
        raise FileNotFoundError(f"ONSPD spine not found at {onspd_path}. Run `postcode update onspd` first.")

    spine = pl.read_parquet(onspd_path, columns=["postcode", "easting", "northing"])
    e = spine["easting"].to_numpy().astype(np.float64)
    n = spine["northing"].to_numpy().astype(np.float64)

    cols: dict[str, object] = {"postcode": spine["postcode"]}

    # 1. Polar coordinates relative to London (Charing Cross)
    lon_e, lon_n = UK_MAJOR_CITIES["london"]
    lon_dist, lon_deg, lon_sin, lon_cos = _polar_from_point(e, n, lon_e, lon_n)
    cols["geo_dist_london_km"] = np.round(lon_dist, 3)
    cols["geo_london_bearing_deg"] = np.round(lon_deg, 1)
    cols["geo_london_bearing_sin"] = np.round(lon_sin, 4)
    cols["geo_london_bearing_cos"] = np.round(lon_cos, 4)

    # 2. Polar coordinates relative to Nearest Major UK City
    city_names = list(UK_MAJOR_CITIES.keys())
    city_e = np.array([UK_MAJOR_CITIES[c][0] for c in city_names], dtype=np.float64)
    city_n = np.array([UK_MAJOR_CITIES[c][1] for c in city_names], dtype=np.float64)

    # Vectorized (n_pc, n_cities) distance matrix
    de_mat = e[:, None] - city_e[None, :]
    dn_mat = n[:, None] - city_n[None, :]
    dist_mat_km = np.hypot(de_mat, dn_mat) / 1000.0
    nearest_idx = np.argmin(dist_mat_km, axis=1)
    row_idx = np.arange(len(e))

    nearest_dist_km = dist_mat_km[row_idx, nearest_idx]
    nearest_de = de_mat[row_idx, nearest_idx]
    nearest_dn = dn_mat[row_idx, nearest_idx]
    nearest_rad = np.arctan2(nearest_de, nearest_dn)
    nearest_deg = np.degrees(nearest_rad) % 360.0

    cols["geo_nearest_city_name"] = [city_names[int(i)] for i in nearest_idx]
    cols["geo_dist_nearest_city_km"] = np.round(nearest_dist_km, 3)
    cols["geo_nearest_city_bearing_deg"] = np.round(nearest_deg, 1)
    cols["geo_nearest_city_bearing_sin"] = np.round(np.sin(nearest_rad), 4)
    cols["geo_nearest_city_bearing_cos"] = np.round(np.cos(nearest_rad), 4)

    # 3. Radial distances to key regional hubs
    for hub in ANCHOR_HUBS:
        he, hn = UK_MAJOR_CITIES[hub]
        cols[f"geo_dist_{hub}_km"] = np.round(np.hypot(e - he, n - hn) / 1000.0, 2)

    # 4. Rotated BNG Cartesian axes (30°, 45°, 60°) to eliminate rectangular tree-split checkerboards
    dx_km = (e - _GB_REF_E) / 1000.0
    dy_km = (n - _GB_REF_N) / 1000.0
    for angle_deg in (30, 45, 60):
        th = math.radians(angle_deg)
        c_th, s_th = math.cos(th), math.sin(th)
        cols[f"geo_rot{angle_deg}_x_km"] = np.round(dx_km * c_th + dy_km * s_th, 3)
        cols[f"geo_rot{angle_deg}_y_km"] = np.round(-dx_km * s_th + dy_km * c_th, 3)

    df = pl.DataFrame(cols)
    silver_path = cfg.silver_dir / "geo.parquet"
    df.write_parquet(silver_path, compression="zstd")
    console.print(
        f"[green]Built Silver Geo Polar/Rotated features:[/green] {silver_path} "
        f"([bold]{df.height:,}[/bold] postcodes × [bold]{df.width - 1}[/bold] features)"
    )
    return silver_path


def run_geo(cfg: PipelineConfig, manifest: Manifest, force: bool = False) -> Path:
    return build_geo_silver(cfg)
