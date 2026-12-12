"""T6 (SPEC §9) on real models: run-spec IDs equal HF tokenizer + chat template output.

Acceptance for issue #5: R1-Distill-Qwen-1.5B on every MATH-500 query. Downloads the tokenizer
and the benchmark at their pinned revisions into the HF cache; skipped without the ml group or
without network access to the Hub.
"""

import pytest

pytest.importorskip("transformers")

from edgeexit.runspec import pipeline  # noqa: E402
from edgeexit.runspec.build import (  # noqa: E402
    build_runspec,
    check_runspec,
    read_runspec,
    write_runspec,
)


def inputs_or_skip(model, benchmark):
    try:
        return pipeline.load_inputs(model, benchmark)
    except OSError as e:  # huggingface_hub and transformers raise OSError subclasses offline
        pytest.skip(f"Hugging Face Hub unavailable: {e}")


@pytest.mark.parametrize(
    "model",
    ["r1-distill-qwen-1.5b", "qwen3-1.7b", "openreasoning-nemotron-1.5b", "nemotron-nano-4b"],
)
def test_t6_math500_from_disk(model, tmp_path):
    inputs = inputs_or_skip(model, "math500")
    write_runspec(tmp_path, build_runspec(inputs), sources=inputs.sources())
    spec = read_runspec(tmp_path, expect={"model_revision": inputs.model.revision})
    assert len(spec.queries) == 500
    assert check_runspec(spec, inputs) == []
