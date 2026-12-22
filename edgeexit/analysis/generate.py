"""Generate traces with NanoInfer, one precision after another, in slots of limited time.

    uv run --group ml python -m edgeexit.analysis.generate --model r1-distill-qwen-1.5b \\
        --benchmark math500 --seed 0 --run bf16:2:direct --run w4-awq:3 --run w4-gptq:3 [--minutes 14]

Each ``--run`` is a precision and its batch size, with ``:direct`` to run without CUDA graphs, which
saves GPU memory. Neither changes an output bit (T3; docs/SPEC.md §5). Traces go to
``data/traces/<model>/<benchmark>/<precision>/seed<n>/``. When ``--minutes`` run out, the engine is
stopped, and the same command later resumes where it was (docs/SPEC.md §5); finished runs are
skipped. The engine's log is appended to ``<directory>.log``, each line with its time, so that
``throughput`` can add up the speed over all slots.

A run resumes only with an engine built from the same commit. Give a copy of the binary with
``--engine`` if the build directory may change before the last slot. A slot must be longer than one
batch at the token limit, or it may make no progress.

The engine is a separate process that reads no input from here, so no Python runs on its path
(ADR-0002).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from edgeexit.manifest import MANIFEST_NAME
from edgeexit.paths import DATA_DIR, REPO_ROOT
from edgeexit.quant.__main__ import snapshot
from edgeexit.runspec.config import load_model
from edgeexit.runspec.pipeline import default_output_dir

NANOINFER = REPO_ROOT / "build" / "nanoinfer" / "nanoinfer"
TRACES_ROOT = DATA_DIR / "traces"
_QUERY = re.compile(r"\[\d+/\d+\] query \d+: (\d+) tokens")


def log_path(traces: Path) -> Path:
    return traces.with_name(traces.name + ".log")


def run_logged(command: Sequence[str], log: Path, *, seconds: float | None = None) -> int | None:
    """Run ``command``, appending its output to ``log``; None if ``seconds`` ran out."""
    log.parent.mkdir(parents=True, exist_ok=True)
    timed_out = threading.Event()
    with open(log, "a", encoding="utf-8") as f:

        def write(line: str) -> None:
            f.write(f"{time.time():.3f} {line}\n")
            f.flush()
            print(line, flush=True)

        write("$ " + " ".join(command))
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )

        def stop() -> None:
            timed_out.set()
            process.terminate()

        timer = threading.Timer(seconds, stop) if seconds is not None else None
        if timer:
            timer.start()
        try:
            for line in process.stdout:
                write(line.rstrip("\n"))
            code = process.wait()
        finally:
            if timer:
                timer.cancel()
            if process.poll() is None:  # this script itself was stopped
                process.terminate()
                process.wait()
        if timed_out.is_set():
            write("stopped: out of time")
            return None
    return code


@dataclass(frozen=True)
class Throughput:
    tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.seconds


def throughput(log: Path) -> Throughput:
    """Output tokens and wall-clock seconds over all slots in a log.

    A slot counts from the end of its setup (the "CUDA graphs" line) to its last finished batch,
    so neither loading nor a batch cut off at the end of a slot counts. A wall-clock speed for
    planning, not a measurement (docs/SPEC.md §6.7).
    """
    tokens, seconds = 0, 0.0
    start = None
    for line in log.read_text(encoding="utf-8").splitlines():
        stamp, _, text = line.partition(" ")
        if text.startswith("$ "):
            start = None
        elif text.startswith("CUDA graphs"):
            start = float(stamp)
        elif (m := _QUERY.match(text)) and start is not None:
            tokens += int(m.group(1))
            seconds += float(stamp) - start
            start = float(stamp)
    if not tokens:
        raise ValueError(f"{log}: no finished query")
    return Throughput(tokens, seconds)


def parse_run(text: str) -> tuple[str, int, bool]:
    """``PRECISION:BATCH[:direct]`` as (precision, batch, without CUDA graphs)."""
    precision, batch, *rest = text.split(":")
    if rest not in ([], ["direct"]):
        raise ValueError(f"--run {text}: expected PRECISION:BATCH[:direct]")
    return precision, int(batch), bool(rest)


def model_dir(model_name: str, precision: str) -> Path:
    if precision != "bf16":
        return DATA_DIR / "quantized" / model_name / precision
    return snapshot(load_model(model_name))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m edgeexit.analysis.generate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="model config name")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="PRECISION:BATCH[:direct]")
    parser.add_argument("--engine", type=Path, default=NANOINFER, help="nanoinfer binary")
    parser.add_argument("--minutes", type=float, help="time for all runs together")
    args = parser.parse_args(argv)

    runs = [parse_run(run) for run in args.run]
    deadline = None if args.minutes is None else time.monotonic() + args.minutes * 60
    for precision, batch, direct in runs:
        out = TRACES_ROOT / args.model / args.benchmark / precision / f"seed{args.seed}"
        if (out / MANIFEST_NAME).exists():
            print(f"{out}: finished, skipped")
            continue
        command = [str(args.engine), "generate"]
        command += ["--spec", str(default_output_dir(args.model, args.benchmark))]
        command += ["--model", str(model_dir(args.model, precision)), "--out", str(out)]
        command += ["--precision", precision, "--seed", str(args.seed), "--batch", str(batch)]
        command += ["--no-cuda-graphs"] if direct else []
        left = None if deadline is None else deadline - time.monotonic()
        code = run_logged(command, log_path(out), seconds=left)
        if code is None:
            print("out of time; run the same command again to go on")
            return 0
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
