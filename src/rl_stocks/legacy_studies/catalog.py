"""Closed-study module catalog for the structural rewrite."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = Path(__file__).with_name("catalog.json")


def load():
    return json.loads(CATALOG_PATH.read_text())


def resolve(path):
    path = str(path)
    spec = load()
    for row in spec["moved"] + spec["retained"]:
        if path in (row["old_path"], row["new_path"], row["old_module"], row["new_module"]):
            return row
    raise KeyError(path)
