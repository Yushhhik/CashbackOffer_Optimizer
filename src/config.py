
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    def __init__(self, data: dict[str, Any], base_dir: Path):
        self.data = data
        self.base_dir = Path(base_dir)

    @classmethod
    def from_file(cls, path: str | Path = "config.yaml") -> "Config":
        path = Path(path).resolve()

        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f) or {}, path.parent)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data

        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]

        return default if node is None else node

    def require(self, dotted: str) -> Any:
        value = self.get(dotted)

        if value is None:
            raise KeyError(
                f"В config.yaml не задан обязательный параметр: {dotted}"
            )

        return value

    def _dir(self, key: str) -> Path:
        path = Path(self.require(key))

        return path if path.is_absolute() else self.base_dir / path

    def raw_path(self, file_key: str) -> Path:
        return (
            self._dir("paths.raw_dir")
            / self.require(f"paths.{file_key}")
        )

    def processed_dir(self) -> Path:
        return self._dir("paths.processed_dir")

    def out_path(self, file_key: str) -> Path:
        return (
            self._dir("paths.output_dir")
            / self.require(f"paths.{file_key}")
        )
