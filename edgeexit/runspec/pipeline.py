"""Build and check run specs from the Hugging Face Hub, at the revisions pinned in configs/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from edgeexit.runspec.benchmarks import Query, fetch, read_queries
from edgeexit.runspec.build import RunSpec, build_runspec, check_runspec, read_runspec
from edgeexit.runspec.config import (
    BenchmarkConfig,
    ModelConfig,
    load_benchmarks,
    load_model,
    load_runspec_config,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

RUNSPEC_ROOT = Path(__file__).resolve().parents[2] / "data" / "runspecs"


def default_output_dir(model_name: str, benchmark: str) -> Path:
    return RUNSPEC_ROOT / model_name / benchmark


def load_tokenizer(model: ModelConfig) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model.model_id, revision=model.revision)


def eos_ids(model: ModelConfig) -> list[int]:
    """End-of-sequence IDs from the model's generation_config.json at the pinned revision."""
    from transformers import GenerationConfig

    eos = GenerationConfig.from_pretrained(model.model_id, revision=model.revision).eos_token_id
    return [eos] if isinstance(eos, int) else list(eos)


@dataclass
class Inputs:
    model: ModelConfig
    bench: BenchmarkConfig
    tok: PreTrainedTokenizerBase
    queries: list[Query]

    def sources(self) -> list[dict[str, Any]]:
        return [
            {"name": "tokenizer", "repo": self.model.model_id, "revision": self.model.revision},
            {
                "name": self.bench.name,
                "repo": self.bench.repo,
                "revision": self.bench.revision,
                "files": self.bench.files,
            },
        ]


def load_inputs(model_name: str, benchmark: str) -> Inputs:
    model = load_model(model_name)
    bench = load_benchmarks()[benchmark]
    return Inputs(model, bench, load_tokenizer(model), read_queries(bench, fetch(bench)))


def build(inputs: Inputs) -> RunSpec:
    return build_runspec(
        inputs.tok,
        inputs.model,
        inputs.bench,
        load_runspec_config(),
        inputs.queries,
        eos_ids=eos_ids(inputs.model),
    )


def check(directory: str | Path) -> list[str]:
    """T6 on a written run spec: rebuild its inputs from the Hub and compare."""
    spec = read_runspec(directory)
    inputs = load_inputs(spec.header["model"]["name"], spec.header["benchmark"]["name"])
    return check_runspec(spec, inputs.tok, inputs.model, inputs.queries, load_runspec_config())
