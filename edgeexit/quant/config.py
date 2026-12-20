"""Load and validate ``configs/quant.yaml``: precisions, calibration, and perplexity sources."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edgeexit.paths import CONFIG_DIR
from edgeexit.runspec.config import ConfigError, is_revision, load_yaml

METHODS = ("awq", "gptq", "fp8-dynamic")


@dataclass(frozen=True)
class Precision:
    code: str  # as `nanoinfer generate --precision` names it
    method: str  # one of METHODS
    num_bits: int | None = None  # integer weights only
    symmetric: bool | None = None
    group_size: int | None = None
    calibration_seq_len: int | None = None  # overrides the calibration's seq_len

    @property
    def needs_calibration(self) -> bool:
        return self.method != "fp8-dynamic"


@dataclass(frozen=True)
class Source:
    """One file of a dataset repo on the Hugging Face Hub, pinned to a commit."""

    repo: str
    revision: str
    file: str

    def as_dict(self) -> dict[str, str]:
        return {"repo": self.repo, "revision": self.revision, "file": self.file}


@dataclass(frozen=True)
class Calibration:
    source: Source
    samples: int
    seq_len: int
    seed: int


@dataclass(frozen=True)
class PerplexitySource:
    name: str
    source: Source
    windows: int | None  # None: every window


@dataclass(frozen=True)
class QuantConfig:
    precisions: dict[str, Precision]
    ignore: list[str]
    calibration: Calibration
    perplexity_seq_len: int
    perplexity_sources: list[PerplexitySource]

    def precision(self, code: str) -> Precision:
        if code not in self.precisions:
            raise ConfigError(f"no precision {code!r}; known: {sorted(self.precisions)}")
        return self.precisions[code]


def _source(raw: dict[str, Any], where: str) -> Source:
    if not is_revision(raw.get("revision")):
        raise ConfigError(f"{where}.revision must be a 40-character commit hash")
    try:
        return Source(repo=str(raw["repo"]), revision=raw["revision"], file=str(raw["file"]))
    except KeyError as e:
        raise ConfigError(f"{where} is missing {e}") from e


def _positive(value: Any, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{where} must be a positive integer, not {value!r}")
    return value


def _precision(code: str, raw: dict[str, Any]) -> Precision:
    method = raw.get("method")
    if method not in METHODS:
        raise ConfigError(f"precision {code}: method must be one of {METHODS}, not {method!r}")
    if method == "fp8-dynamic":
        if "weights" in raw or "calibration_seq_len" in raw:
            raise ConfigError(f"precision {code}: fp8-dynamic takes no weights or calibration")
        return Precision(code=code, method=method)
    seq_len = raw.get("calibration_seq_len")
    w = raw.get("weights") or {}
    bits = _positive(w.get("num_bits"), f"precision {code}: num_bits")
    if bits not in (3, 4):
        raise ConfigError(f"precision {code}: num_bits must be 3 or 4, not {bits}")
    if not isinstance(w.get("symmetric"), bool):
        raise ConfigError(f"precision {code}: symmetric must be true or false")
    return Precision(
        code=code,
        method=method,
        num_bits=bits,
        symmetric=w["symmetric"],
        group_size=_positive(w.get("group_size"), f"precision {code}: group_size"),
        calibration_seq_len=None
        if seq_len is None
        else _positive(seq_len, f"precision {code}: calibration_seq_len"),
    )


def load_quant_config(path: Path = CONFIG_DIR / "quant.yaml") -> QuantConfig:
    raw = load_yaml(path)
    try:
        cal, ppl = raw["calibration"], raw["perplexity"]
        precisions = {code: _precision(code, p) for code, p in raw["precisions"].items()}
        sources = [
            PerplexitySource(
                name=name,
                source=_source(s, f"perplexity.sources.{name}"),
                windows=None
                if s.get("windows") is None
                else _positive(s["windows"], f"perplexity.sources.{name}.windows"),
            )
            for name, s in ppl["sources"].items()
        ]
        return QuantConfig(
            precisions=precisions,
            ignore=[str(x) for x in raw["ignore"]],
            calibration=Calibration(
                source=_source(cal, "calibration"),
                samples=_positive(cal["samples"], "calibration.samples"),
                seq_len=_positive(cal["seq_len"], "calibration.seq_len"),
                seed=int(cal["seed"]),
            ),
            perplexity_seq_len=_positive(ppl["seq_len"], "perplexity.seq_len"),
            perplexity_sources=sources,
        )
    except (KeyError, TypeError, AttributeError) as e:
        raise ConfigError(f"{path}: malformed ({e!r})") from e
