"""Regenerate every golden file for one model (docs/SPEC.md §6.8).

    uv run --group ml python -m edgeexit.oracle [--model ID] [--revision REV] [--out DIR]
    uv run --group ml python -m edgeexit.oracle --quantized DIR [--out DIR]

Downloads the checkpoint into the Hugging Face cache if needed, tokenizes the fixed prompts
below, and writes op cases and model cases under ``data/golden/<org>--<name>/``.

``--quantized`` takes a quantized model built by ``edgeexit.quant`` instead, and writes
``data/golden/<org>--<name>--<precision>/``. Its reference uses the model's dequantized
weights (``edgeexit/oracle/quantized.py``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# Pinned so the default command always loads the same weights; pass --revision main to move.
DEFAULT_REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
DEFAULT_THREADS = 8

# Fixed prompts for the model cases: name -> (text, apply the chat template?).
PROMPTS: dict[str, tuple[str, bool]] = {
    "plain": ("The capital of France is", False),
    "chat_math": (
        "What is the sum of the first 20 positive integers? "
        "Please reason step by step, and put your final answer within \\boxed{}.",
        True,
    ),
    "chat_long": (
        "Continue this sequence for ten more terms and explain the rule: "
        + ", ".join(str(n * n) for n in range(1, 41)),
        True,
    ),
}


def tokenize_prompts(tokenizer: PreTrainedTokenizerBase) -> dict[str, list[int]]:
    ids = {}
    for name, (text, chat) in PROMPTS.items():
        if chat:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
            )
            ids[name] = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        else:
            ids[name] = tokenizer(text)["input_ids"]
    return ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m edgeexit.oracle", description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument(
        "--revision",
        help=f"branch, tag, or commit to load (default: {DEFAULT_REVISION} for {DEFAULT_MODEL}, "
        "main for other models)",
    )
    parser.add_argument(
        "--quantized",
        type=Path,
        help="a quantized model built by edgeexit.quant, instead of --model",
    )
    parser.add_argument("--out", type=Path, help="output directory (default: data/golden/...)")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch CPU threads")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="replace an existing golden set: write a new one beside it, then swap it in",
    )
    args = parser.parse_args(argv)
    if args.quantized is not None:
        return _quantized(args, argv)
    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from edgeexit.oracle.generate import (
        default_output_dir,
        file_sha256,
    )

    out = args.out or default_output_dir(args.model)
    local = Path(
        snapshot_download(
            args.model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(local)
    model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.bfloat16)
    prompts = tokenize_prompts(tokenizer)
    provenance = {
        "model_id": args.model,
        "model_revision": local.name,  # the snapshot directory is named by commit hash
        "checkpoint_sha256": {p.name: file_sha256(p) for p in sorted(local.glob("*.safetensors"))},
        "prompts": {
            name: {"text": text, "chat_template": chat, "num_tokens": len(prompts[name])}
            for name, (text, chat) in PROMPTS.items()
        },
        "command": "python -m edgeexit.oracle " + " ".join(argv or sys.argv[1:]),
    }
    return _write(args, model, prompts, out, provenance)


def _write(args, model, prompts, out: Path, provenance: dict, **kwargs) -> int:
    from edgeexit.oracle.generate import generate_golden, replace_golden

    write = replace_golden if args.replace else generate_golden
    index = write(model, prompts, out, provenance=provenance, threads=args.threads, **kwargs)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in files)
    print(f"wrote {len(files)} files ({size / 2**20:.1f} MiB) for {len(index['cases'])} cases")
    print(f"index: {out / 'index.json'}")
    return 0


def _quantized(args: argparse.Namespace, argv: list[str] | None) -> int:
    from transformers import AutoTokenizer

    from edgeexit.manifest import MANIFEST_NAME, file_sha256, read_manifest
    from edgeexit.oracle.generate import default_output_dir
    from edgeexit.oracle.quantized import reference_models

    if args.revision is not None or args.model != DEFAULT_MODEL:
        raise SystemExit("--quantized takes its model ID and revision from its manifest")
    model_dir = args.quantized
    manifest = read_manifest(model_dir, kind="quantized_model")
    out = args.out or default_output_dir(f"{manifest['model_id']}--{manifest['precision']}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    m16, m32, info = reference_models(model_dir)
    prompts = tokenize_prompts(tokenizer)
    provenance = {
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "precision": manifest["precision"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "manifest_sha256": file_sha256(model_dir / MANIFEST_NAME),
        "quantization": {**manifest["quantization"], **info},
        "prompts": {
            name: {"text": text, "chat_template": chat, "num_tokens": len(prompts[name])}
            for name, (text, chat) in PROMPTS.items()
        },
        "command": "python -m edgeexit.oracle " + " ".join(argv or sys.argv[1:]),
    }
    return _write(
        args,
        m16,
        prompts,
        out,
        provenance,
        reference=m32,
        weights_dtype=info["weights"],
        linear_attrs={"input_quantization": info["input_quantization"]},
    )


if __name__ == "__main__":
    raise SystemExit(main())
