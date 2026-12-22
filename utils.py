"""
utils.py — Shared utilities for DynaEval.
"""

from __future__ import annotations

import json
import os
import random
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def new_sequence_id(domain: str, source_dataset: str, source_id: str) -> str:
    """Generate a deterministic-ish sequence ID."""
    suffix = uuid.uuid4().hex[:8]
    return f"{domain[:3].upper()}-{source_dataset.replace(' ', '_')}-{source_id}-{suffix}"


# ---------------------------------------------------------------------------
# Date / time
# ---------------------------------------------------------------------------

def date_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: List[Dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)


def sample_without_replacement(population: List[Any], k: int, seed: int | None = None) -> List[Any]:
    rng = random.Random(seed)
    return rng.sample(population, min(k, len(population)))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_result(log_dir: str | Path, filename: str, record: Dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL log file."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / filename
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sanitize_model_name(model: str) -> str:
    """Replace characters invalid in filenames."""
    for ch in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
        model = model.replace(ch, '_')
    return model


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts/ directory."""
    prompt_dir = Path(__file__).parent / "prompts"
    path = prompt_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def fill_prompt(template: str, variables: Dict[str, str]) -> str:
    """Replace [[KEY]] placeholders in a prompt template."""
    for key, val in variables.items():
        template = template.replace(f"[[{key}]]", str(val))
    return template
