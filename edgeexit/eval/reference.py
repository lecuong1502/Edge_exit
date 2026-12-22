"""Generate a sample of answers with Hugging Face, to check the grader by hand (issue #20).

    uv run --group ml python -m edgeexit.eval.reference --model r1-distill-qwen-1.5b \\
        --sample gsm8k=5 --sample math500=6 --out DIR

Takes the first queries of each run spec, samples with the model's main settings, and writes a new
directory: ``config.json``, how the sample was made, and ``reference.jsonl``, each query's final
text (after ``</think>``) with our grade. A person or agent then judges each answer by reading it.

The sample tests the grader, not the model: its token limit is short, so its accuracy means
nothing. ``--skip-thinking`` closes the think block at once, for models whose prompt opens it
(R1-Distill), so that every query gets a short answer, right or wrong.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgeexit.eval.grade import THINK_END, detokenize, grade_text, split_text
from edgeexit.manifest import repo_commit
from edgeexit.runspec.build import read_runspec
from edgeexit.runspec.pipeline import default_output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.eval.reference",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="model config name")
    parser.add_argument("--sample", action="append", required=True, metavar="BENCHMARK=N")
    parser.add_argument("--seed", type=int, default=0, help="torch seed")
    parser.add_argument("--batch", type=int, default=20, help="queries of any benchmark at once")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--skip-thinking", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="output directory, must be new")
    args = parser.parse_args(argv)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    commit = repo_commit()
    queries = []
    for sample in args.sample:
        benchmark, _, count = sample.partition("=")
        spec = read_runspec(default_output_dir(args.model, benchmark))
        queries += [(benchmark, q) for q in spec.queries[: int(count)]]
    # The model, its EOS tokens, and its main sampling are the same in all of its run specs.
    model_id, source = spec.model["model_id"], {"revision": spec.model["revision"]}
    eos, sampling = spec.header["eos_ids"], spec.header["sampling"]["main"]

    args.out.mkdir(parents=True)
    tok = AutoTokenizer.from_pretrained(model_id, **source)
    skip = f"\n{THINK_END}\n\n" if args.skip_thinking else ""
    suffix = tok.encode(skip, add_special_tokens=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **source
    ).eval()
    config = {
        "commit": commit,
        "model_id": model_id,
        **source,
        **{k: v for k, v in vars(args).items() if k != "out"},
        "sampling": sampling,
        "libraries": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(args.seed)
    with open(args.out / "reference.jsonl", "w", encoding="utf-8") as f:
        for start in range(0, len(queries), args.batch):
            batch = queries[start : start + args.batch]
            prompts = [q["prompt_ids"] + suffix for _, q in batch]
            width = max(map(len, prompts))
            ids = [[eos[0]] * (width - len(p)) + p for p in prompts]
            mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
            with torch.inference_mode():
                out = model.generate(
                    input_ids=torch.tensor(ids, device="cuda"),
                    attention_mask=torch.tensor(mask, device="cuda"),
                    do_sample=True,
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos,
                    pad_token_id=eos[0],
                )
            for (benchmark, q), row in zip(batch, out[:, width:].tolist(), strict=True):
                end = next((i for i, t in enumerate(row) if t in eos), None)
                finished = end is not None
                text = detokenize(tok, row[: end + 1] if finished else row, eos_ids=eos)
                reasoning, final = split_text(text, finished=finished)
                record = {
                    "model": args.model,
                    "benchmark": benchmark,
                    "source_id": q["source_id"],
                    "gold_answer": q["gold_answer"],
                    "choices": q["meta"].get("choices"),
                    "skip_thinking": args.skip_thinking,
                    "finish_reason": "eos" if finished else "max_tokens",
                    "final_text": final,
                    "grade": grade_text(q, reasoning, final, finished=finished),
                    "commit": commit,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{start + len(batch)}/{len(queries)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
