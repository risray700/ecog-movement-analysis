"""Read analysis paths and cohort selections from an untracked config file."""

import argparse
import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).with_name("showcase.local.json")


def read_config(path, workflow):
    try:
        config = json.loads(Path(path).read_text())
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Config not found at {path}. Copy showcase.example.json and fill in your local settings."
        ) from error

    if workflow == "mahalanobis_heatmaps" and workflow not in config:
        return config
    return config.get("paths", {}) | config[workflow]


def parse_config(workflow, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        return read_config(args.config, workflow)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
