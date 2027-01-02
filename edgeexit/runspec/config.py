"""Load and validate the run-spec configs under ``configs/`` (docs/SPEC.md §6.2)."""

from __future__ import annotations

import math
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from edgeexit.paths import CONFIG_DIR


class ConfigError(ValueError):
    """A config file is missing, malformed, or inconsistent."""


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError as e:
        raise ConfigError(f"no config at {path}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


def is_revision(value: object) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(c in string.hexdigits for c in value)


@dataclass(frozen=True)
class Sampling:
    """Sampling settings for one branch kind. temperature 0 = greedy; top_k 0 = off."""

    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise ConfigError(f"temperature {self.temperature} must be >= 0")
        if not (0 < self.top_p <= 1):
            raise ConfigError(f"top_p {self.top_p} must be in (0, 1]")
        if self.top_k < 0:
            raise ConfigError(f"top_k {self.top_k} must be >= 0")
        if self.max_new_tokens <= 0:
            raise ConfigError(f"max_new_tokens {self.max_new_tokens} must be > 0")

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> Sampling:
        try:
            return cls(
                temperature=float(raw["temperature"]),
                top_p=float(raw["top_p"]),
                top_k=int(raw["top_k"]),
                max_new_tokens=int(raw["max_new_tokens"]),
            )
        except KeyError as e:
            raise ConfigError(f"sampling settings need {e.args[0]}") from e

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
        }


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_id: str
    revision: str
    role: str
    system_prompt: str | None
    template_kwargs: dict[str, Any]
    reasoning: str
    sampling: Sampling
    benchmarks: list[str]  # ADR-0007: which benchmarks this model runs

    def messages(self, user_prompt: str) -> list[dict[str, str]]:
        system = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return [*system, {"role": "user", "content": user_prompt}]


def model_names(config_dir: Path = CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in (config_dir / "models").glob("*.yaml"))


def load_model(name: str, config_dir: Path = CONFIG_DIR) -> ModelConfig:
    path = config_dir / "models" / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"no model config {name!r}; known: {model_names(config_dir)}")
    raw = load_yaml(path)
    if raw.get("name") != name:
        raise ConfigError(f"{path}: name {raw.get('name')!r} must match the file name")
    if not is_revision(raw.get("revision")):
        raise ConfigError(f"{path}: revision must be a 40-character commit hash")
    if raw.get("role") not in ("main", "extension"):
        raise ConfigError(f"{path}: role must be main or extension")
    return ModelConfig(
        name=name,
        model_id=raw["model_id"],
        revision=raw["revision"],
        role=raw["role"],
        system_prompt=raw.get("system_prompt"),
        template_kwargs=dict(raw.get("template_kwargs") or {}),
        reasoning=raw.get("reasoning", ""),
        sampling=Sampling.parse(raw["sampling"]),
        benchmarks=[str(b) for b in raw.get("benchmarks", [])],
    )


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    repo: str
    revision: str
    files: list[str]
    split: str
    format: str
    prompt_template: str
    choice_seed: int | None = None

    def render(self, **fields: str) -> str:
        return self.prompt_template.format(**fields)


BENCHMARK_FORMATS = ("math500", "gsm8k", "aime", "gpqa")


def load_benchmarks(path: Path = CONFIG_DIR / "benchmarks.yaml") -> dict[str, BenchmarkConfig]:
    raw = load_yaml(path)
    prompts = raw.get("prompts", {})
    out = {}
    for name, b in raw.get("benchmarks", {}).items():
        if not is_revision(b.get("revision")):
            raise ConfigError(f"{path}: {name}.revision must be a 40-character commit hash")
        if b.get("format") not in BENCHMARK_FORMATS:
            raise ConfigError(f"{path}: {name}.format must be one of {BENCHMARK_FORMATS}")
        if b.get("prompt") not in prompts:
            raise ConfigError(f"{path}: {name}.prompt {b.get('prompt')!r} is not in prompts")
        out[name] = BenchmarkConfig(
            name=name,
            repo=b["repo"],
            revision=b["revision"],
            files=list(b["files"]),
            split=b["split"],
            format=b["format"],
            prompt_template=prompts[b["prompt"]],
            choice_seed=b.get("choice_seed"),
        )
    return out


def run_matrix(config_dir: Path = CONFIG_DIR) -> list[tuple[str, str]]:
    """Every (model, benchmark) pair to build, from each model's ``benchmarks`` (ADR-0007)."""
    known = load_benchmarks(config_dir / "benchmarks.yaml")
    pairs = []
    for name in model_names(config_dir):
        model = load_model(name, config_dir)
        unknown = [b for b in model.benchmarks if b not in known]
        if unknown or not model.benchmarks:
            raise ConfigError(
                f"model {name}: benchmarks {model.benchmarks} must name {list(known)}"
            )
        pairs += [(name, b) for b in model.benchmarks]
    return pairs


@dataclass(frozen=True)
class InsertedString:
    """A string a method inserts into or watches for in the token stream."""

    name: str
    text: str
    source: str


@dataclass(frozen=True)
class StopStrings:
    """Strings at whose first occurrence in its text a side branch stops."""

    name: str
    strings: list[str]
    source: str
    case_sensitive: bool = True  # If not, the strings are in lowercase.


@dataclass(frozen=True)
class Cue:
    name: str
    text: str
    match: str  # "word" or "substring"
    case_sensitive: bool


@dataclass(frozen=True)
class BranchKind:
    code: int  # the 7-bit kind field of a side-branch ID (SPEC §4.3)
    sampling: Sampling


@dataclass(frozen=True)
class RunSpecConfig:
    think_end: str
    step_boundary: str
    probe_prompts: list[InsertedString]
    exit_suffixes: list[InsertedString]
    answer_delimiters: list[InsertedString]
    cues: list[Cue]
    cue_sets: dict[str, list[str]]
    branch_kinds: dict[str, BranchKind] = field(default_factory=dict)
    prompt_variants: dict[str, InsertedString] = field(default_factory=dict)
    stop_strings: list[StopStrings] = field(default_factory=list)


MAX_VARIANTS = 256  # the 8-bit variant field of a side-branch ID (SPEC §4.3)


def _strings(path: Path, raw: dict[str, Any], key: str) -> list[InsertedString]:
    items = [InsertedString(s["name"], s["text"], s.get("source", "")) for s in raw.get(key, [])]
    names = [s.name for s in items]
    if len(set(names)) != len(names):
        raise ConfigError(f"{path}: {key} names must be unique")
    if len(items) > MAX_VARIANTS:
        raise ConfigError(f"{path}: {key} has {len(items)} entries; at most {MAX_VARIANTS} fit")
    return items


def load_runspec_config(path: Path = CONFIG_DIR / "runspec.yaml") -> RunSpecConfig:
    raw = load_yaml(path)
    cues = []
    for c in raw.get("cues", []):
        if c.get("match") not in ("word", "substring"):
            raise ConfigError(f"{path}: cue {c.get('name')!r} match must be word or substring")
        cues.append(Cue(str(c["name"]), str(c["text"]), c["match"], bool(c["case_sensitive"])))
    cue_names = {c.name for c in cues}
    if len(cue_names) != len(cues):
        raise ConfigError(f"{path}: cue names must be unique")
    cue_sets = {k: [str(n) for n in v] for k, v in raw.get("cue_sets", {}).items()}
    for set_name, members in cue_sets.items():
        undefined = [n for n in members if n not in cue_names]
        if undefined:
            raise ConfigError(f"{path}: cue set {set_name!r} names undefined cues {undefined}")
    kinds = {
        name: BranchKind(int(k["code"]), Sampling.parse(k["sampling"]))
        for name, k in raw.get("branch_kinds", {}).items()
    }
    codes = [k.code for k in kinds.values()]
    if len(set(codes)) != len(codes) or not all(1 <= c < 128 for c in codes):
        raise ConfigError(f"{path}: branch kind codes must be unique and in 1..127")
    stops = [
        StopStrings(
            s["name"],
            [str(t) for t in s["strings"]],
            s.get("source", ""),
            bool(s.get("case_sensitive", True)),
        )
        for s in raw.get("stop_strings", [])
    ]
    if len({s.name for s in stops}) != len(stops) or not all(s.strings for s in stops):
        raise ConfigError(f"{path}: stop_strings need unique names and at least one string each")
    if any(t == "" for s in stops for t in s.strings):
        raise ConfigError(f"{path}: a stop string must not be empty")
    if any(t != t.lower() for s in stops if not s.case_sensitive for t in s.strings):
        raise ConfigError(f"{path}: a stop string that ignores case must be in lowercase")
    return RunSpecConfig(
        think_end=raw["think_end"],
        step_boundary=raw["step_boundary"],
        probe_prompts=_strings(path, raw, "probe_prompts"),
        exit_suffixes=_strings(path, raw, "exit_suffixes"),
        answer_delimiters=_strings(path, raw, "answer_delimiters"),
        cues=cues,
        cue_sets=cue_sets,
        branch_kinds=kinds,
        prompt_variants={s.name: s for s in _strings(path, raw, "prompt_variants")},
        stop_strings=stops,
    )
