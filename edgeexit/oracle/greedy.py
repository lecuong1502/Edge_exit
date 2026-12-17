"""Check NanoInfer's greedy output against Hugging Face, token by token (docs/SPEC.md §6.9).

    uv run --group ml python -m edgeexit.oracle.greedy --spec DIR --outputs FILE --out FILE

HF runs once over each prompt plus NanoInfer's output, in FP32 on the CPU, and its most likely
token at every position is compared with the token NanoInfer chose there. If no position differs,
HF greedy decoding of the prompt gives the same output: each token HF would choose is the next
token of the sequence it was given. After a first difference, the later positions still check
NanoInfer's choices on NanoInfer's own prefix.

NanoInfer computes at BF16 and the reference at FP32, so near-ties can flip. A mismatch counts as
explained only if it is as small as HF's own BF16 error at the same position:

    margin    = z32[HF's token] - z32[NanoInfer's token]        (>= 0)
    tolerance = 2 * max over the vocabulary of |z16 - z32|      (each of the two logits can move)

where z32 and z16 are HF's logits at FP32 and BF16. The check fails if any mismatch is larger.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from edgeexit.manifest import file_sha256, read_manifest, repo_commit

if TYPE_CHECKING:
    from transformers import PreTrainedModel

DEFAULT_THREADS = 8
POSITIONS_PER_CHUNK = 64  # LM head positions at a time: full logits would need gigabytes.


def check_sequence(
    m32: PreTrainedModel, m16: PreTrainedModel, prompt: Sequence[int], output: Sequence[int]
) -> dict[str, Any]:
    """Compare ``output`` with HF's most likely token at each of its positions."""
    ids = torch.tensor([[*prompt, *output[:-1]]])
    chosen = torch.tensor(list(output))
    first = len(prompt) - 1  # The position whose logits choose output[0].
    mismatches = []
    with torch.inference_mode():
        h32 = m32.model(input_ids=ids).last_hidden_state[0, first:]
        h16 = None  # HF is slow at BF16 on a CPU: run it only if a token differs.
        for start in range(0, len(output), POSITIONS_PER_CHUNK):
            part = slice(start, start + POSITIONS_PER_CHUNK)
            z32 = m32.lm_head(h32[part])
            best = z32.argmax(-1)
            for row in (best != chosen[part]).nonzero()[:, 0].tolist():
                index = start + row
                z = z32[row].double()
                if h16 is None:
                    h16 = m16.model(input_ids=ids).last_hidden_state[0, first:]
                z_bf16 = m16.lm_head(h16[index]).double()
                hf_token, token = int(best[row]), int(chosen[index])
                margin = float(z[hf_token] - z[token])
                tolerance = 2 * float((z_bf16 - z).abs().max())
                mismatches.append(
                    {
                        "index": index,
                        "token": token,
                        "hf_token": hf_token,
                        "hf_bf16_token": int(z_bf16.argmax()),
                        "margin": margin,
                        "tolerance": tolerance,
                        "explained": margin <= tolerance,
                    }
                )
    return {
        "tokens": len(output),
        "first_divergence": mismatches[0]["index"] if mismatches else None,
        "mismatches": mismatches,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_outputs(
    m32: PreTrainedModel, m16: PreTrainedModel, spec_dir: Path, outputs: Path
) -> dict[str, Any]:
    """Check every record of ``outputs`` (from ``nanoinfer generate``) and return the report."""
    manifest = read_manifest(spec_dir, kind="runspec")
    prompts = {q["query_id"]: q["prompt_ids"] for q in _read_jsonl(spec_dir / "queries.jsonl")}
    queries = []
    for record in _read_jsonl(outputs):
        query_id = record["query_id"]
        if query_id not in prompts:
            raise ValueError(f"{outputs}: query_id {query_id} is not in the run spec")
        result = check_sequence(m32, m16, prompts[query_id], record["output_ids"])
        queries.append({"query_id": query_id, **result})
        print(
            f"query {query_id}: {result['tokens']} tokens, "
            f"{len(result['mismatches'])} mismatches, first at {result['first_divergence']}",
            file=sys.stderr,
        )
    mismatches = [m for q in queries for m in q["mismatches"]]
    return {
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "benchmark": manifest["benchmark"],
        "checked_by_commit": repo_commit(),
        "outputs_sha256": file_sha256(outputs),
        "summary": {
            "queries": len(queries),
            "identical_queries": sum(not q["mismatches"] for q in queries),
            "tokens": sum(q["tokens"] for q in queries),
            "mismatches": len(mismatches),
            "unexplained": sum(not m["explained"] for m in mismatches),
        },
        "queries": queries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.oracle.greedy",
        description="Check NanoInfer's greedy output against Hugging Face, token by token.",
    )
    parser.add_argument("--spec", type=Path, required=True, help="run spec directory")
    parser.add_argument("--outputs", type=Path, required=True, help="outputs.jsonl to check")
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON report")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch CPU threads")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already")

    from transformers import AutoModelForCausalLM

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest = read_manifest(args.spec, kind="runspec")

    def load(dtype: torch.dtype) -> PreTrainedModel:
        return AutoModelForCausalLM.from_pretrained(
            manifest["model_id"],
            revision=manifest["model_revision"],
            dtype=dtype,
            attn_implementation="eager",
        ).eval()

    report = check_outputs(load(torch.float32), load(torch.bfloat16), args.spec, args.outputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]))
    return 1 if report["summary"]["unexplained"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
