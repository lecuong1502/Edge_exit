"""Build the quantized models of the main matrix, and check their perplexity (issue #15).

    uv run --group quant --group ml python -m edgeexit.quant build [--model NAME ...]
        [--precision CODE ...] [--root DIR]
    uv run --group quant --group ml python -m edgeexit.quant perplexity [--model NAME ...]
        [--precision CODE ...] [--root DIR] [--out DIR]

``build`` writes ``<root>/<model>/<precision>/`` (default root: ``data/quantized``) for each
model (default: every main-matrix model) and precision of ``configs/quant.yaml``.

``perplexity`` scores each model's BF16 snapshot and its quantized models over the sources of
``configs/quant.yaml``, and writes ``results.json`` into a new run directory under
``data/perplexity/``, named by its run ID. It also prints the table as Markdown.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgeexit.manifest import MANIFEST_NAME, file_sha256, read_manifest, repo_commit
from edgeexit.paths import DATA_DIR
from edgeexit.quant import data
from edgeexit.quant.config import QuantConfig, load_quant_config
from edgeexit.runspec.config import ModelConfig, load_model, model_names

BF16 = "bf16"
QUANTIZED_ROOT = DATA_DIR / "quantized"
PERPLEXITY_ROOT = DATA_DIR / "perplexity"


def main_models() -> list[str]:
    return [n for n in model_names() if load_model(n).role == "main"]


def snapshot(model: ModelConfig) -> Path:
    """The model's BF16 weights and tokenizer at its pinned revision, in the HF cache."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model.model_id,
            revision=model.revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
    )


def encoder(tokenizer: Any) -> data.Encode:
    return lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]


def ids_sha256(windows: Sequence[Sequence[int]]) -> str:
    """A digest of token windows, so that a record pins exactly what a step read."""
    return hashlib.sha256(json.dumps([list(w) for w in windows]).encode()).hexdigest()


def calibration(
    cfg: QuantConfig, tokenizer: Any, seq_len: int
) -> tuple[list[list[int]], dict[str, Any]]:
    cal = cfg.calibration
    texts = data.read_c4(data.fetch(cal.source))
    ids = data.calibration_windows(
        texts, encoder(tokenizer), samples=cal.samples, seq_len=seq_len, seed=cal.seed
    )
    record = {
        **cal.source.as_dict(),
        "samples": cal.samples,
        "seq_len": seq_len,
        "seed": cal.seed,
        "selection": "random windows of random documents longer than seq_len (GPTQ's C4 draw)",
        "ids_sha256": ids_sha256(ids),
    }
    return ids, record


def already_built(out: Path, model: ModelConfig, code: str) -> bool:
    """Whether ``out`` holds a finished build of ``model`` at ``code``; refuses another one."""
    if not (out / MANIFEST_NAME).exists():
        return False
    read_manifest(
        out,
        kind="quantized_model",
        expect={"model_id": model.model_id, "model_revision": model.revision, "precision": code},
    )
    return True


def build(args: argparse.Namespace, cfg: QuantConfig) -> int:
    from transformers import AutoTokenizer

    from edgeexit.quant.build import build_quantized_model

    codes = args.precision or list(cfg.precisions)
    for name in args.model or main_models():
        model = load_model(name)
        src = snapshot(model)
        windows: dict[int, tuple[list[list[int]], dict[str, Any]]] = {}  # by seq_len
        for code in codes:
            precision = cfg.precision(code)
            out = args.root / name / code
            if already_built(out, model, code):  # a rerun after a failure goes on from here
                print(f"{name}: {code} is built already in {out}", flush=True)
                continue
            cal_ids = cal_record = None
            if precision.needs_calibration:
                seq_len = precision.calibration_seq_len or cfg.calibration.seq_len
                if seq_len not in windows:
                    print(f"{name}: drawing calibration windows of {seq_len} tokens", flush=True)
                    windows[seq_len] = calibration(cfg, AutoTokenizer.from_pretrained(src), seq_len)
                cal_ids, cal_record = windows[seq_len]
            print(f"{name}: building {code} into {out}", flush=True)
            start = time.monotonic()
            m = build_quantized_model(
                src,
                out,
                precision,
                ignore=cfg.ignore,
                model_id=model.model_id,
                model_revision=model.revision,
                calibration_ids=cal_ids,
                calibration=cal_record,
            )
            print(
                f"{name}: built {code} in {time.monotonic() - start:.0f} s, "
                f"LM head {m['lm_head_dtype']}",
                flush=True,
            )
            gc.collect()
    return 0


def benchmark_prompts() -> list[str]:
    """Every benchmark query's prompt, so that perplexity text never repeats a query."""
    from edgeexit.runspec.benchmarks import fetch, read_queries
    from edgeexit.runspec.config import load_benchmarks

    return [
        q.prompt for bench in load_benchmarks().values() for q in read_queries(bench, fetch(bench))
    ]


def perplexity_windows(cfg: QuantConfig, tokenizer: Any, prompts: Sequence[str]) -> dict:
    encode, seq_len = encoder(tokenizer), cfg.perplexity_seq_len
    out = {}
    for s in cfg.perplexity_sources:
        path = data.fetch(s.source)
        if s.name == "wikitext2":
            ids = data.wikitext_ids(data.read_parquet_rows(path, ["text"]), encode)
        elif s.name == "reasoning":
            columns = ["problem", "generations", "is_reasoning_complete", "correctness_math_verify"]
            docs = data.reasoning_documents(data.read_parquet_rows(path, columns), prompts)
            ids = data.document_ids(docs, encode, (s.windows or 0) * seq_len)
        else:
            raise ValueError(f"no reader for perplexity source {s.name!r}")
        out[s.name] = data.windows(ids, seq_len, s.windows)
    return out


def _device() -> dict[str, Any]:
    import torch

    return {"name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}


def perplexity(args: argparse.Namespace, cfg: QuantConfig) -> int:
    codes = args.precision or [BF16, *cfg.precisions]
    names = args.model or main_models()
    # Every quantized model must exist before the first slow step.
    for name in names:
        for code in codes:
            if code != BF16:
                cfg.precision(code)
                if not (args.root / name / code / MANIFEST_NAME).exists():
                    raise FileNotFoundError(
                        f"no quantized model {args.root / name / code}; build it"
                    )
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from edgeexit.quant.perplexity import perplexity as score

    commit = repo_commit()
    run_id = f"ppl-{datetime.now():%Y%m%d-%H%M%S}-{commit[:7]}"
    out = (args.out or PERPLEXITY_ROOT) / run_id
    prompts = benchmark_prompts()
    rows = []
    for name in names:
        model_cfg = load_model(name)
        src = snapshot(model_cfg)
        windows = perplexity_windows(cfg, AutoTokenizer.from_pretrained(src), prompts)
        for code in codes:
            path, manifest_sha = src, None
            if code != BF16:
                path = args.root / name / code
                read_manifest(
                    path,
                    kind="quantized_model",
                    expect={
                        "model_id": model_cfg.model_id,
                        "model_revision": model_cfg.revision,
                        "precision": code,
                    },
                )
                manifest_sha = file_sha256(path / MANIFEST_NAME)
            model = AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, device_map="cuda"
            ).eval()
            row = {
                "model": name,
                "model_id": model_cfg.model_id,
                "model_revision": model_cfg.revision,
                "precision": code,
                "path": str(path),
                "manifest_sha256": manifest_sha,
            }
            for source, w in windows.items():
                row[source] = {**score(model, w), "ids_sha256": ids_sha256(w)}
            rows.append(row)
            print(
                f"{name} {code}: " + ", ".join(f"{s} {row[s]['perplexity']:.3f}" for s in windows),
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()

    results = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nanoinfer_commit": commit,
        "command": "python -m edgeexit.quant " + " ".join(sys.argv[1:]),
        "seq_len": cfg.perplexity_seq_len,
        "sources": {
            s.name: {**s.source.as_dict(), "windows": s.windows} for s in cfg.perplexity_sources
        },
        "device": _device(),
        "libraries": {
            lib: importlib.metadata.version(lib)
            for lib in ("torch", "transformers", "compressed-tensors", "llmcompressor")
        },
        "rows": rows,
    }
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(markdown_table(results))
    print(f"results: {out / 'results.json'}")
    return 0


def markdown_table(results: dict[str, Any]) -> str:
    sources = list(results["sources"])
    head = "| Model | Precision | " + " | ".join(f"PPL {s}" for s in sources) + " |"
    lines = [head, "|---|---|" + "---:|" * len(sources)]
    for r in results["rows"]:
        values = " | ".join(f"{r[s]['perplexity']:.3f}" for s in sources)
        lines.append(f"| {r['model']} | {r['precision']} | {values} |")
    lines.append(f"\nRun `{results['run_id']}`, seq_len {results['seq_len']}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m edgeexit.quant", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "perplexity"):
        p = sub.add_parser(command)
        p.add_argument("--model", action="append", help="model config name (repeatable)")
        p.add_argument("--precision", action="append", help="precision code (repeatable)")
        p.add_argument("--root", type=Path, default=QUANTIZED_ROOT, help="quantized model root")
        if command == "perplexity":
            p.add_argument("--out", type=Path, help=f"run directory parent ({PERPLEXITY_ROOT})")
    args = parser.parse_args(argv)
    cfg = load_quant_config()
    return build(args, cfg) if args.command == "build" else perplexity(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
