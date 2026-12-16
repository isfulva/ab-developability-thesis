"""CLI entrypoint for building paired_hl_6cdr and vhh_3cdr from live SAbDab2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from abdev.data.build_sabdab2_dataset import build_sabdab2_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paired_hl_6cdr and vhh_3cdr from SAbDab2")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_sabdab2.yaml",
        help="Path to YAML dataset configuration.",
    )
    args = parser.parse_args()

    with open(Path(args.config), "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    summary = build_sabdab2_datasets(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
