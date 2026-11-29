"""Every JSON file under data/ is a valid, portable document: UTF-8 without a byte-order mark, strict JSON (no
NaN / Infinity, no duplicate keys), not empty, and free of paths that only exist on the machine that built it."""

import json
import os
import re

import pytest

from utils import layout

# A folder path of the build machine inside a string value: a Windows drive path or a Unix home / temp folder.
MACHINE_PATH = re.compile(r"\b[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)+|(?<![\w.])/(?:home|Users|tmp|mnt)/[\w.-]+/")
ALLOWED_PATHS = ("/home/claude/",)      # quoted in the Day 62 / 69 text that explains the Day 18 fix


def _json_files():
    found = []
    for folder, _, names in os.walk(layout.DATA_DIR):
        found += [layout.rel(os.path.join(folder, n)) for n in names if n.lower().endswith(".json")]
    return sorted(found)


JSON_FILES = _json_files()


def _unique(pairs):
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {sorted({k for k in keys if keys.count(k) > 1})}"
    return dict(pairs)


def _no_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def _load(path):
    with open(layout.abspath(path), "rb") as f:
        raw = f.read()
    assert not raw.startswith(b"\xef\xbb\xbf"), "byte-order mark"
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_no_constant)


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def test_the_data_folder_has_json_files():
    assert len(JSON_FILES) >= 80


@pytest.mark.parametrize("path", JSON_FILES)
def test_json_file_is_valid(path):
    document = _load(path)
    assert isinstance(document, (dict, list)) and document, "empty document"


@pytest.mark.parametrize("path", JSON_FILES)
def test_json_file_has_no_machine_paths(path):
    hits = sorted({m.group(0) for text in _strings(_load(path)) for m in MACHINE_PATH.finditer(text)
                   if not m.group(0).startswith(ALLOWED_PATHS)})
    assert not hits, f"paths of the build machine: {hits[:3]}"


def test_every_json_file_belongs_to_a_day():
    listed = {p for _, _, p in layout.FILES if p.endswith(".json")}
    assert listed <= set(JSON_FILES)
    for path in JSON_FILES:
        assert layout.day_of(path) is not None, path
