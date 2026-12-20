"""Read the measurement records of online queries, ``measurements.jsonl`` (docs/SPEC.md §6.7).

NanoInfer writes one record per query (``nanoinfer generate --measure``). This reader is strict:
a record with a missing or unknown field, or a value of the wrong type, is refused, so a change of
the format cannot pass unnoticed. The committed fixture ``nanoinfer/tests/data/measurements.jsonl``
is the contract: the C++ writer must produce it, and this reader must read it.

Offline only: this module never runs on a measured path (ADR-0002).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The fields of a record: each maps to its type, or to the fields of a nested object.
# "count" is a non-negative JSON integer, "real" a non-negative number, "names" a list of strings,
# and a trailing "?" allows null.
SCHEMA: dict[str, Any] = {
    "query_id": "count",
    "seed": "count?",
    "prompt_tokens": "count",
    "output_tokens": "count",
    "time_ms": {"prefill": "real", "decode": "real", "probe": "real", "answer": "real"},
    "wall_ms": "real",
    "energy_mj": "count",
    "idle_power_mw": "real",
    "gpu": {
        "samples": "count",
        "temperature_c": {"start": "count", "max": "count", "end": "count"},
        "sm_clock_mhz": {"min": "count", "mean": "real", "max": "count"},
        "memory_clock_mhz": {"min": "count", "max": "count"},
        "power_limit_mw": "count?",
        "clocks_event_reasons": "names",
        "peak_memory_used_bytes": "count",
    },
}


@dataclass(frozen=True)
class Measurement:
    """One online query. ``record`` keeps every field as read; the rest are the common ones."""

    query_id: int
    prompt_tokens: int
    output_tokens: int
    energy_mj: int
    wall_ms: float
    idle_power_mw: float
    gpu_time_ms: float  # The four phases together.
    record: dict[str, Any]

    @property
    def idle_energy_mj(self) -> float:
        """What the GPU would have used idle over the same window (mW x ms = µJ)."""
        return self.idle_power_mw * self.wall_ms / 1000.0

    @property
    def incremental_energy_mj(self) -> float:
        """The energy above the idle baseline (RESEARCH_PLAN.md §6.5)."""
        return self.energy_mj - self.idle_energy_mj


def _check(value: Any, kind: Any, where: str) -> None:
    if isinstance(kind, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{where}: expected an object")
        missing = kind.keys() - value.keys()
        unknown = value.keys() - kind.keys()
        if missing or unknown:
            raise ValueError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")
        for key, sub in kind.items():
            _check(value[key], sub, f"{where}.{key}")
        return
    if kind.endswith("?"):
        if value is None:
            return
        kind = kind[:-1]
    if kind == "names":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where}: expected a list of names")
        return
    is_int = isinstance(value, int) and not isinstance(value, bool)
    is_number = is_int or isinstance(value, float)
    ok = {
        "count": is_int and value >= 0,
        "real": is_number and value >= 0,
    }[kind]
    if not ok:
        raise ValueError(f"{where}: {value!r} is not a valid {kind}")


def parse_measurement(record: dict[str, Any], where: str = "record") -> Measurement:
    """Check one record against SCHEMA and return it."""
    _check(record, SCHEMA, where)
    t = record["time_ms"]
    return Measurement(
        query_id=record["query_id"],
        prompt_tokens=record["prompt_tokens"],
        output_tokens=record["output_tokens"],
        energy_mj=record["energy_mj"],
        wall_ms=float(record["wall_ms"]),
        idle_power_mw=float(record["idle_power_mw"]),
        gpu_time_ms=float(t["prefill"] + t["decode"] + t["probe"] + t["answer"]),
        record=record,
    )


def read_measurements(path: Path) -> list[Measurement]:
    """Read every record of a ``measurements.jsonl`` file, in order."""
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            out.append(parse_measurement(json.loads(line), f"{path}:{number}"))
    if not out:
        raise ValueError(f"{path}: no records")
    return out
