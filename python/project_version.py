from __future__ import annotations

from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = PROJECT_ROOT / "Cargo.toml"


def _package_field(name: str) -> str:
    text = CARGO_TOML.read_text(encoding="utf-8")
    package = re.search(r"(?ms)^\[package\]\s*$\n(.*?)(?=^\[|\Z)", text)
    if package is None:
        raise RuntimeError(f"[package] not found in {CARGO_TOML}")
    match = re.search(rf'(?m)^\s*{re.escape(name)}\s*=\s*"([^"]+)"\s*$', package.group(1))
    if match is None:
        raise RuntimeError(f"package.{name} not found in {CARGO_TOML}")
    return match.group(1)


PROJECT_NAME = _package_field("name")
PROJECT_VERSION = _package_field("version")
PROJECT_ID = f"{PROJECT_NAME}/{PROJECT_VERSION}"


def print_banner(component: str) -> None:
    print(f"Russian draughts {component} v{PROJECT_VERSION}")
