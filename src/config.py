"""Загрузка параметров из params.yaml и общие пути."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: Path = ROOT / "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        params = yaml.safe_load(f)
    for key, value in params["paths"].items():
        params["paths"][key] = ROOT / value
    return params
