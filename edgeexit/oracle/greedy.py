"""Check NanoInfer's greedy output against Hugging Face, token by token (docs/SPEC.md §6.9).

    uv run --group ml python -m edgeexit.oracle.greedy --spec DIR --outputs FILE --out FILE

HF runs once over each prompt plus NanoInfer's output, in FP32 on the CPU, and its most likely
token at every position is compared with the token NanoInfer chose there. If no position differs,
HF greedy decoding with the same EOS tokens and token limit gives the same output: each token HF
would choose is the next token of the sequence it was given, and the output is checked to stop in
the right place. After a first difference, the later positions still check NanoInfer's choices on
NanoInfer's own prefix.

NanoInfer computes at BF16 and the reference at FP32, so near-ties can flip. A mismatch counts as
explained only if it is within the typical error of HF's own BF16 path at the same position:

    margin    = z32[HF's token] - z32[NanoInfer's token]        (>= 0)
    tolerance = 2 * mean over the vocabulary of |z16 - z32|     (each of the two logits can move)

where z32 and z16 are HF's logits at FP32 and BF16. The check fails if any mismatch is larger.
The report also counts the positions where HF's second choice would be explained: the fewer there
are, the harder it is for a wrong engine to pass.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from edgeexit.manifest import file_sha256, read_manifest, repo_commit

if TYPE_CHECKING:
    from transformers import PreTrainedModel

DEFAULT_THREADS = 8
LIBRARIES = ("torch", "transformers")
POSITIONS_PER_CHUNK = 64  # LM head positions at a time: full logits would need gigabytes.


def check_sequence(
    m32: PreTrainedModel, m16: PreTrainedModel, prompt: Sequence[int], output: Sequence[int]
) -> dict[str, Any]:
    """Compare ``output`` with HF's most likely token at each of its positions."""
    ids = torch.tensor([[*prompt, *output[:-1]]])
    chosen = torch.tensor(list(output))
    first = len(prompt) - 1  # The position whose logits choose output[0].
    mismatches = []
    runner_up_explained = 0
    with torch.inference_mode():
        h32 = m32.model(input_ids=ids.to(m32.device)).last_hidden_state[0, first:]
        h16 = m16.model(input_ids=ids.to(m16.device)).last_hidden_state[0, first:]
        for start in range(0, len(output), POSITIONS_PER_CHUNK):
            part = slice(start, start + POSITIONS_PER_CHUNK)
            z32 = m32.lm_head(h32[part]).float().cpu()
            z16 = m16.lm_head(h16[part]).float().cpu()
            tolerance = 2 * (z16 - z32).abs().double().mean(-1)
            top = z32.topk(2, dim=-1).values.double()
            runner_up_explained += int((top[:, 0] - top[:, 1] <= tolerance).sum())
            best = z32.argmax(-1)
            for row in (best != chosen[part]).nonzero()[:, 0].tolist():
                hf_token, token = int(best[row]), int(chosen[start + row])
                margin = float(z32[row, hf_token].double() - z32[row, token].double())
                mismatches.append(
                    {
                        "index": start + row,
                        "token": token,
                        "hf_token": hf_token,
                        "hf_bf16_token": int(z16[row].argmax()),
                        "margin": margin,
                        "tolerance": float(tolerance[row]),
                        "explained": margin <= float(tolerance[row]),
                    }
                )
    return {
        "tokens": len(output),
        "first_divergence": mismatches[0]["index"] if mismatches else None,
        "runner_up_explained": runner_up_explained,
        "mismatches": mismatches,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _check_stops(records: list[dict[str, Any]], eos_ids: set[int]) -> None:
    """Refuse outputs that do not stop where greedy decoding would: at an EOS or the limit."""
    if not records:
        raise ValueError("no records to check")
    for r in records:
        where, ids, reason = f"query_id {r['query_id']}", r["output_ids"], r["finish_reason"]
        if not ids:
            raise ValueError(f"{where}: no output tokens")
        if eos_ids.intersection(ids[:-1]):
            raise ValueError(f"{where}: the output goes on after an EOS token")
        if reason == "eos" and ids[-1] not in eos_ids:
            raise ValueError(f"{where}: finished by EOS, but does not end with an EOS token")
        if reason not in ("eos", "max_tokens") or (reason == "max_tokens" and ids[-1] in eos_ids):
            raise ValueError(f"{where}: finish_reason {reason!r} does not fit the output")
    # outputs.jsonl does not record the limit, but every query of a run has the same one.
    limits = {len(r["output_ids"]) for r in records if r["finish_reason"] == "max_tokens"}
    if len(limits) > 1 or any(len(r["output_ids"]) > n for r in records for n in limits):
        raise ValueError(f"the outputs do not share one token limit: cut at {sorted(limits)}")


def check_outputs(
    m32: PreTrainedModel, m16: PreTrainedModel, spec_dir: Path, outputs: Path
) -> dict[str, Any]:
    """Check every record of ``outputs`` (from ``nanoinfer generate``) and return the report."""
    manifest = read_manifest(spec_dir, kind="runspec")
    prompts = {q["query_id"]: q["prompt_ids"] for q in _read_jsonl(spec_dir / "queries.jsonl")}
    eos_ids = set(json.loads((spec_dir / "runspec.json").read_text())["eos_ids"])
    records = _read_jsonl(outputs)
    for r in records:
        if r["query_id"] not in prompts:
            raise ValueError(f"{outputs}: query_id {r['query_id']} is not in the run spec")
    _check_stops(records, eos_ids)
    queries = []
    for r in records:
        result = check_sequence(m32, m16, prompts[r["query_id"]], r["output_ids"])
        queries.append({"query_id": r["query_id"], "finish_reason": r["finish_reason"], **result})
        print(
            f"query {r['query_id']}: {result['tokens']} tokens, "
            f"{len(result['mismatches'])} mismatches, first at {result['first_divergence']}",
            file=sys.stderr,
        )
    mismatches = [m for q in queries for m in q["mismatches"]]
    return {
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "benchmark": manifest["benchmark"],
        "outputs_sha256": file_sha256(outputs),
        "checked_by": {
            "commit": repo_commit(),
            "reference": f"HF FP32 on {m32.device.type}",
            "tolerance_path": f"HF BF16 on {m16.device.type}",
            "torch_num_threads": torch.get_num_threads(),
            "libraries": {lib: importlib.metadata.version(lib) for lib in LIBRARIES},
        },
        "summary": {
            "queries": len(queries),
            "identical_queries": sum(not q["mismatches"] for q in queries),
            "tokens": sum(q["tokens"] for q in queries),
            "mismatches": len(mismatches),
            "unexplained": sum(not m["explained"] for m in mismatches),
            "largest_margin": max((m["margin"] for m in mismatches), default=None),
            "runner_up_explained": sum(q["runner_up_explained"] for q in queries),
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
    parser.add_argument(
        "--bf16-device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="where HF runs its BF16 path, for the tolerance only; a CPU takes minutes per query",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists already")

    from transformers import AutoModelForCausalLM

    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Needed by the next line.
    torch.use_deterministic_algorithms(True)
    manifest = read_manifest(args.spec, kind="runspec")

    def load(dtype: torch.dtype) -> PreTrainedModel:
        return AutoModelForCausalLM.from_pretrained(
            manifest["model_id"],
            revision=manifest["model_revision"],
            dtype=dtype,
            attn_implementation="eager",
        ).eval()

    m16 = load(torch.bfloat16).to(args.bf16_device)
    report = check_outputs(load(torch.float32), m16, args.spec, args.outputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]))
    return 1 if report["summary"]["unexplained"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
