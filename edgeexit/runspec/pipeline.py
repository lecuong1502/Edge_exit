"""Build and check run specs from the Hugging Face Hub, at the revisions pinned in configs/."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from edgeexit.paths import DATA_DIR
from edgeexit.runspec.benchmarks import fetch, read_queries
from edgeexit.runspec.build import RunSpecInputs, check_runspec, read_runspec
from edgeexit.runspec.config import (
    ModelConfig,
    load_benchmarks,
    load_model,
    load_runspec_config,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

RUNSPEC_ROOT = DATA_DIR / "runspecs"


def default_output_dir(model_name: str, benchmark: str, variant: str | None = None) -> Path:
    return RUNSPEC_ROOT / model_name / (f"{benchmark}-{variant}" if variant else benchmark)


def load_tokenizer(model: ModelConfig) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model.model_id, revision=model.revision)


def eos_ids(model: ModelConfig) -> list[int]:
    """End-of-sequence IDs from the model's generation_config.json at the pinned revision."""
    from transformers import GenerationConfig

    eos = GenerationConfig.from_pretrained(model.model_id, revision=model.revision).eos_token_id
    return [eos] if isinstance(eos, int) else list(eos)


def load_inputs(model_name: str, benchmark: str, variant: str | None = None) -> RunSpecInputs:
    """Fetch the tokenizer, EOS IDs, and benchmark queries at their pinned revisions."""
    model = load_model(model_name)
    bench = load_benchmarks()[benchmark]
    cfg = load_runspec_config()
    return RunSpecInputs(
        tok=load_tokenizer(model),
        model=model,
        bench=bench,
        cfg=cfg,
        queries=read_queries(bench, fetch(bench)),
        eos_ids=eos_ids(model),
        variant=cfg.prompt_variants[variant] if variant else None,
    )


def check(directory: str | Path) -> list[str]:
    """T6 on a written run spec: fetch its inputs again and compare."""
    spec = read_runspec(directory)
    variant = spec.header.get("prompt_variant", {}).get("name")
    return check_runspec(spec, load_inputs(spec.model["name"], spec.benchmark["name"], variant))
