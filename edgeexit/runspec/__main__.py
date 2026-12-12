"""Build run specs, or check them against Hugging Face (T6).

    uv run --group ml python -m edgeexit.runspec build --model qwen3-1.7b --benchmark math500
    uv run --group ml python -m edgeexit.runspec build --all
    uv run --group ml python -m edgeexit.runspec check data/runspecs/r1-distill-qwen-1.5b/math500

Run specs go to ``data/runspecs/<model>/<benchmark>/`` by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from edgeexit.runspec.config import load_benchmarks, model_names

    parser = argparse.ArgumentParser(prog="python -m edgeexit.runspec", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build run specs")
    b.add_argument("--model", choices=model_names())
    b.add_argument("--benchmark", choices=list(load_benchmarks()))
    b.add_argument("--all", action="store_true", help="every model and benchmark in configs/")
    b.add_argument("--out", type=Path, help="output directory (one model and benchmark only)")
    b.add_argument("--replace", action="store_true", help="overwrite an existing run spec")
    b.add_argument("--no-check", action="store_true", help="skip T6 after building")
    c = sub.add_parser("check", help="T6: compare a run spec with HF tokenizer output")
    c.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args(argv)

    from edgeexit.runspec import pipeline
    from edgeexit.runspec.build import write_runspec

    if args.command == "check":
        failed = 0
        for d in args.directories:
            problems = pipeline.check(d)
            failed += bool(problems)
            print(f"T6 {'FAIL' if problems else 'pass'}: {d}")
            for p in problems[:20]:
                print(f"  {p}")
        return 1 if failed else 0

    if args.all:
        if args.model or args.benchmark or args.out:
            parser.error("--all builds every model and benchmark; drop --model/--benchmark/--out")
        pairs = [(m, bench) for m in model_names() for bench in load_benchmarks()]
    elif args.model and args.benchmark:
        pairs = [(args.model, args.benchmark)]
    else:
        parser.error("give --all, or both --model and --benchmark")
    failed = 0
    for model_name, bench_name in pairs:
        inputs = pipeline.load_inputs(model_name, bench_name)
        out = args.out or pipeline.default_output_dir(model_name, bench_name)
        write_runspec(out, pipeline.build(inputs), sources=inputs.sources(), replace=args.replace)
        status = "built"
        if not args.no_check:
            problems = pipeline.check(out)
            failed += bool(problems)
            status += f", T6 {'FAIL' if problems else 'pass'}"
            for p in problems[:20]:
                print(f"  {p}")
        print(f"{model_name}/{bench_name}: {len(inputs.queries)} queries, {status} -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
