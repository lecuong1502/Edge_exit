"""Build run specs, or check them against Hugging Face (T6).

    uv run --group ml python -m edgeexit.runspec build --model qwen3-1.7b --benchmark math500
    uv run --group ml python -m edgeexit.runspec build --all
    uv run --group ml python -m edgeexit.runspec check data/runspecs/r1-distill-qwen-1.5b/math500

Inputs are the configs under ``configs/``; run specs go to ``data/runspecs/<model>/<benchmark>/``.
``--prompt-variant nothinking`` builds the prompts of NoThinking [20] into
``data/runspecs/<model>/<benchmark>-nothinking/``: W. Ma, J. He, C. Snell, T. Griggs, S. Min,
M. Zaharia, "Reasoning Models Can Be Effective Without Thinking" (arXiv:2504.09858), reimplemented
from the paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _report(label: str, problems: list[str]) -> bool:
    """Print a T6 result; return True if it failed."""
    print(f"T6 {'FAIL' if problems else 'pass'}: {label}")
    for p in problems[:20]:
        print(f"  {p}")
    return bool(problems)


def main(argv: list[str] | None = None) -> int:
    from edgeexit.runspec.config import (
        load_benchmarks,
        load_runspec_config,
        model_names,
        run_matrix,
    )

    parser = argparse.ArgumentParser(prog="python -m edgeexit.runspec", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_cmd = sub.add_parser("build", help="build run specs, then run T6 on them")
    build_cmd.add_argument("--model", choices=model_names())
    build_cmd.add_argument("--benchmark", choices=list(load_benchmarks()))
    build_cmd.add_argument(
        "--prompt-variant",
        choices=list(load_runspec_config().prompt_variants),
        help="end every prompt with this text of configs/runspec.yaml",
    )
    build_cmd.add_argument("--all", action="store_true", help="every pair in the model matrix")
    build_cmd.add_argument("--out", type=Path, help="output directory (one pair only)")
    build_cmd.add_argument("--replace", action="store_true", help="overwrite an existing run spec")
    check_cmd = sub.add_parser("check", help="T6: compare run specs with HF tokenizer output")
    check_cmd.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args(argv)

    if args.command == "build":
        matrix = run_matrix()
        if args.all:
            if args.model or args.benchmark or args.out:
                parser.error("--all builds the whole matrix; drop --model/--benchmark/--out")
            pairs = matrix
        elif args.model and args.benchmark:
            pairs = [(args.model, args.benchmark)]
            if pairs[0] not in matrix:
                parser.error(
                    f"{args.model} does not run {args.benchmark} (ADR-0007; "
                    f"configs/models/{args.model}.yaml lists its benchmarks)"
                )
        else:
            parser.error("give --all, or both --model and --benchmark")

    from edgeexit.runspec import pipeline
    from edgeexit.runspec.build import build_runspec, write_runspec

    failed = False
    if args.command == "check":
        for d in args.directories:
            failed |= _report(str(d), pipeline.check(d))
        return int(failed)

    for model_name, bench_name in pairs:
        inputs = pipeline.load_inputs(model_name, bench_name, args.prompt_variant)
        out = args.out or pipeline.default_output_dir(model_name, bench_name, args.prompt_variant)
        write_runspec(out, build_runspec(inputs), sources=inputs.sources(), replace=args.replace)
        label = f"{model_name}/{bench_name} ({len(inputs.queries)} queries) -> {out}"
        failed |= _report(label, pipeline.check(out))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
