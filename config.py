"""
config.py — DynaEval global configuration.

Override any value by setting the corresponding environment variable or by
passing keyword arguments when importing this module.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
LOGS_DIR = ROOT_DIR / "logs"
RESULTS_DIR = ROOT_DIR / "results"

for _d in (DATA_DIR, RAW_DIR, LOGS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM API
# ---------------------------------------------------------------------------
# Set OPENAI_API_KEY (or AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT) in env.
# OPENAI_BASE_URL lets you point to any OpenAI-compatible server (vLLM, etc.).
OPENAI_API_KEY: str = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str | None = os.environ.get("OPENAI_BASE_URL", None)
AZURE_API_KEY: str = os.environ.get("AZURE_OPENAI_API_KEY", "")
AZURE_ENDPOINT: str = os.environ.get("AZURE_OPENAI_ENDPOINT", "")

# Default models
BUILDER_MODEL: str = os.environ.get("DYNAEVAL_BUILDER_MODEL", "gpt-4o")   # for DSC, ESE, data gen
ESE_MODEL: str = os.environ.get("DYNAEVAL_ESE_MODEL", "gpt-4o-mini")      # can be a lighter model
EVAL_MODEL: str = os.environ.get("DYNAEVAL_EVAL_MODEL", "gpt-4o-mini")    # default evaluated model

# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------
TARGET_SEQUENCES: int = 600             # Total dialogue sequences to generate
AVG_TURNS: int = 4                      # Average turns per sequence (3–6)
MIN_TURNS: int = 3
MAX_TURNS: int = 6

# Domain targets (number of *base* samples to draw)
DOMAIN_TARGETS = {
    "math": 200,
    "code": 150,
    "database": 150,
    "planning": 100,
}

# ΔE operation distribution targets (approximate)
DELTA_TARGETS = {
    "Add": 0.35,
    "Modify": 0.35,
    "Delete": 0.30,
}
IMPLICIT_RATIO: float = 0.40            # fraction of ΔE ops that are implicit

# ---------------------------------------------------------------------------
# Evaluation conditions
# ---------------------------------------------------------------------------
EVAL_CONDITIONS = [
    "oracle",           # Complete task context + E_t + Q_t (single-turn upper bound)
    "full_history",     # Full dialogue history + Q_t
    "ese_augmented",    # Full history + current ΔE_t + Q_t; model infers E_hat_t
    "current_only",     # Only latest env state + Q_t (no history)
    "no_context",       # Only Q_t
]

# ---------------------------------------------------------------------------
# Logging & reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
MAX_RETRIES: int = 3
REQUEST_TIMEOUT: int = int(os.environ.get("DYNAEVAL_REQUEST_TIMEOUT", "600"))  # seconds; reasoning models can be slow
TEMPERATURE_BUILD: float = 0.7        # for data generation
TEMPERATURE_EVAL: float = 0.0         # deterministic for evaluation

# MiMo supports a provider-specific thinking switch via extra_body:
#   {"thinking": {"type": "enabled" | "disabled"}}
# Leave unset to keep the provider default. Set DYNAEVAL_MIMO_THINKING=disabled
# when evaluating MiMo without deep-thinking content in the visible response.
MIMO_THINKING: str | None = os.environ.get("DYNAEVAL_MIMO_THINKING") or None

# Qwen3-style OpenAI-compatible servers such as vLLM commonly expose thinking
# through chat_template_kwargs.enable_thinking. Leave unset to keep provider
# defaults. Set DYNAEVAL_QWEN_THINKING=enabled or disabled when supported.
QWEN_THINKING: str | None = os.environ.get("DYNAEVAL_QWEN_THINKING") or None

# LLM-as-judge fallback for answer checking.
# Set DYNAEVAL_JUDGE_MODEL to a model name to enable (e.g. "gpt-4o-mini").
# When set, rule-based checks run first; only on failure is the LLM called.
# Set to empty string or leave unset to disable (rule-based only).
# DYNAEVAL_JUDGE_BASE_URL / DYNAEVAL_JUDGE_API_KEY let you point the judge
# at a different server/endpoint than the model under evaluation.
# If unset, they fall back to OPENAI_BASE_URL / OPENAI_API_KEY.
JUDGE_MODEL: str | None = os.environ.get("DYNAEVAL_JUDGE_MODEL") or None
JUDGE_BASE_URL: str | None = (
    os.environ.get("DYNAEVAL_JUDGE_BASE_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or None
)
JUDGE_API_KEY: str = (
    os.environ.get("DYNAEVAL_JUDGE_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or ""
)
