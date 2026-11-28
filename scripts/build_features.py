
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.features import build_all
from src.io_utils import load_raw, write_table

log = logging.getLogger("build_features")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Подготовка признаков для cashback optimizer"
    )

    parser.add_argument(
        "--config",
        default="config.yaml",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = Config.from_file(args.config)

    log.info("Загрузка исходных данных")
    raw = load_raw(cfg)

    log.info("Расчёт признаков")
    tables = build_all(raw, cfg)

    output_dir = cfg.processed_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}

    for name, frame in tables.items():
        path = write_table(
            frame,
            output_dir,
            name,
        )

        metadata[name] = {
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "file": path.name,
        }

        log.info(
            "%s: %d строк -> %s",
            name,
            len(frame),
            path,
        )

    metadata_path = output_dir / "meta.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info("Признаки сохранены в %s", output_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
