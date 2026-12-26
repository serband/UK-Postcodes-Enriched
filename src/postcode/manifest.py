"""Manifest tracking upstream source versions for incremental updates."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Manifest:
    def __init__(self, bronze_dir: Path) -> None:
        self.path = bronze_dir / "manifest.json"
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"sources": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")

    def get(self, source: str) -> dict[str, Any] | None:
        return self._data.get("sources", {}).get(source)

    def is_up_to_date(self, source: str, version_id: str, local_file: Path) -> bool:
        entry = self.get(source)
        if not entry:
            return False
        return entry.get("version_id") == version_id and local_file.exists()

    def record(self, source: str, version_id: str, metadata: dict[str, Any]) -> None:
        self._data.setdefault("sources", {})[source] = {
            "version_id": version_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }
        self.save()

    def all_sources(self) -> dict[str, Any]:
        return dict(self._data.get("sources", {}))
