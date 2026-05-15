from __future__ import annotations

import os

FILTERPASS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def abs_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(FILTERPASS_DIR, path)


def sibling_repo(name: str) -> str:
    return os.path.normpath(os.path.join(FILTERPASS_DIR, "..", name))
