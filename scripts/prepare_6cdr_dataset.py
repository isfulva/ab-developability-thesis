"""CLI entrypoint for building the Abalign 6-CDR H+L+AG dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from abdev.data.build_dataset import build_6cdr_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 6-CDR paired H+L+AG dataset")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_6cdr.yaml",
        help="Path to YAML dataset build configuration.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    summary = build_6cdr_dataset(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
