"""Configuration loader for the postcode pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline.yaml"


@dataclass(frozen=True)
class PipelineConfig:
    postcode_prefix: str | None
    active_only: bool
    require_coordinates: bool
    bronze_dir: Path
    silver_dir: Path
    gold_dir: Path
    crs: str
    bbox_pad_m: int
    buffers_m: dict[str, int]
    osm_regions: list[str]
    ppd_rolling_years: int
    ppd_min_txns: int

    def ensure_dirs(self) -> None:
        self.bronze_dir.mkdir(parents=True, exist_ok=True)
        self.silver_dir.mkdir(parents=True, exist_ok=True)
        self.gold_dir.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | None = None) -> PipelineConfig:
    cfg_path = path or DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    scope = raw.get("scope", {})
    paths = raw.get("paths", {})
    spatial = raw.get("spatial", {})
    osm = raw.get("osm", {})
    ppd = raw.get("ppd", {})

    prefix = scope.get("postcode_prefix")
    if isinstance(prefix, str):
        prefix = prefix.strip().upper() or None

    return PipelineConfig(
        postcode_prefix=prefix,
        active_only=bool(scope.get("active_only", True)),
        require_coordinates=bool(scope.get("require_coordinates", True)),
        bronze_dir=(PROJECT_ROOT / paths.get("bronze", "data/bronze")).resolve(),
        silver_dir=(PROJECT_ROOT / paths.get("silver", "data/silver")).resolve(),
        gold_dir=(PROJECT_ROOT / paths.get("gold", "data/gold")).resolve(),
        crs=str(spatial.get("crs", "EPSG:27700")),
        bbox_pad_m=int(spatial.get("bbox_pad_m", 5000)),
        buffers_m={k: int(v) for k, v in spatial.get("buffers_m", {}).items()},
        osm_regions=[str(r) for r in osm.get("regions", [])],
        ppd_rolling_years=int(ppd.get("rolling_years", 5)),
        ppd_min_txns=int(ppd.get("min_txns_credibility", 5)),
    )
