"""Shared helpers: project paths, config loading, hashing."""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Turn a path from config.yaml (relative to the project root) into an absolute path."""
    return ROOT / relative


def normalize_text(text: str) -> str:
    """Lowercase, keep only letters/digits, collapse spaces. Used for exact-duplicate hashing."""
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def sha1(text: str, length: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def strip_company(title: str, aliases: list[str]) -> str:
    """Remove company names from a headline, so similarity reflects the story, not the shared name."""
    out = title
    for a in sorted(aliases, key=len, reverse=True):
        out = re.sub(rf"(?i)\b{re.escape(a)}(?:'s)?\b", " ", out)
    return re.sub(r"\s+", " ", out).strip() or title


def extract_numbers(text: str) -> set[str]:
    """Numbers in a headline, without thousands separators: 'Rs 5,531 cr, up 2.5%' -> {'5531', '2.5'}.
    Skips numbers glued to letters (Q2, FY27) and years (2026), which say little about the story."""
    nums = {n.replace(",", "").rstrip(".") for n in re.findall(r"(?<![A-Za-z\d])\d[\d,]*\.?\d*", text)}
    return {n for n in nums if not re.fullmatch(r"(19|20)\d\d", n)}
