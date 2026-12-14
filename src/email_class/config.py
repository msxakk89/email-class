"""Load and validate a classification config (TOML).

Everything task-specific lives in the config: where the emails are, which
zero-shot NLI model scores them, the prompt (how each email is presented to the
model and how each hypothesis is phrased), the criteria (hypotheses), how
hypothesis scores roll up into groups, and the final score formulas.
"""

from __future__ import annotations

import hashlib
import json
import os
import string
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from email_class.formula import Formula

DEFAULT_MODEL = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
AGGREGATIONS = {"max", "mean", "min"}
ATTRIBUTIONS = {"auto", "sender", "recipients"}
# Placeholders available in [prompt] premise.
PREMISE_FIELDS = {"subject", "sender", "sender_name", "sender_address", "recipients", "date", "body"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Hypothesis:
    id: str
    group: str
    text: str


@dataclass(frozen=True)
class Example:
    text: str
    expect: dict[str, str] = field(default_factory=dict)
    subject: str = ""
    sender: str = "someone@example.com"


@dataclass
class Config:
    path: Path
    name: str
    sources: list[Path]
    patterns: list[str]
    self_addresses: set[str]
    exclude: list[str]
    attribute: str
    max_words: int
    strip_quotes: bool
    prefilter: str | None
    model: str
    device: str | None
    batch_size: int
    premise: str
    hypothesis_template: str
    hypotheses: list[Hypothesis]
    hypothesis_aggregation: str
    email_aggregation: str
    scores: dict[str, Formula]
    output_dir: Path
    examples: list[Example]

    @property
    def groups(self) -> list[str]:
        return list(dict.fromkeys(h.group for h in self.hypotheses))

    def scoring_key(self) -> str:
        """Identity of everything that changes per-email scores (for the cache)."""
        payload = {
            "model": self.model,
            "premise": self.premise,
            "hypothesis_template": self.hypothesis_template,
            "hypotheses": [[h.id, h.text] for h in self.hypotheses],
            "max_words": self.max_words,
            "strip_quotes": self.strip_quotes,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _resolve(base: Path, value: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    return path if path.is_absolute() else (base / path).resolve()


def _require(table: dict[str, Any], key: str, where: str) -> Any:
    if key not in table:
        raise ConfigError(f"missing '{key}' in [{where}]")
    return table[key]


def _check_template(template: str, allowed: set[str], key: str) -> None:
    try:
        fields = {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    except ValueError as error:
        raise ConfigError(f"[prompt] {key}: {error} (write literal braces as {{{{ and }}}})") from error
    unknown = fields - allowed
    if unknown:
        allowed_text = ", ".join("{" + f + "}" for f in sorted(allowed))
        raise ConfigError(f"[prompt] {key}: unknown placeholder(s) {sorted(unknown)}; use {allowed_text}")


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from error
    base = path.parent

    sources = data.get("sources", {})
    paths = _require(sources, "paths", "sources")
    if not isinstance(paths, list) or not paths:
        raise ConfigError("[sources] paths must be a non-empty list")

    inputs = data.get("input", {})
    model = data.get("model", {})
    if str(model.get("backend", "nli")).lower() != "nli" or "options" in model:
        raise ConfigError("[model] takes name, device and batch_size only (scoring is zero-shot NLI)")
    prompt = data.get("prompt", {})
    premise = str(_require(prompt, "premise", "prompt")).strip("\n")
    hypothesis_template = str(_require(prompt, "hypothesis_template", "prompt"))
    _check_template(premise, PREMISE_FIELDS, "premise")
    _check_template(hypothesis_template, {""}, "hypothesis_template")
    if "{}" not in hypothesis_template:
        raise ConfigError("[prompt] hypothesis_template must contain {} (where the hypothesis text goes)")

    hypotheses = []
    for index, row in enumerate(data.get("hypotheses", []), start=1):
        where = f"hypotheses #{index}"
        hypotheses.append(
            Hypothesis(
                id=str(_require(row, "id", where)).strip(),
                group=str(_require(row, "group", where)).strip(),
                text=str(_require(row, "text", where)).strip(),
            )
        )
    if not hypotheses:
        raise ConfigError("define at least one [[hypotheses]] entry")
    ids = [h.id for h in hypotheses]
    if len(set(ids)) != len(ids):
        raise ConfigError("hypothesis ids must be unique")

    scoring = data.get("scoring", {})
    hyp_agg = str(scoring.get("hypothesis_aggregation", "max"))
    email_agg = str(scoring.get("email_aggregation", "max"))
    for name, value in (("hypothesis_aggregation", hyp_agg), ("email_aggregation", email_agg)):
        if value not in AGGREGATIONS:
            raise ConfigError(f"[scoring] {name} must be one of {sorted(AGGREGATIONS)}")
    groups = list(dict.fromkeys(h.group for h in hypotheses))
    formulas: dict[str, Formula] = {}
    raw_scores = scoring.get("scores") or {group: group for group in groups}
    for name, expression in raw_scores.items():
        if name in groups:
            if expression != name:
                raise ConfigError(f"score '{name}' clashes with a hypothesis group name")
        formulas[name] = Formula(str(expression), allowed=set(groups) | set(formulas))

    attribute = str(data.get("people", {}).get("attribute", "auto"))
    if attribute not in ATTRIBUTIONS:
        raise ConfigError(f"[people] attribute must be one of {sorted(ATTRIBUTIONS)}")

    examples = [
        Example(
            text=str(_require(row, "text", f"examples #{i}")),
            expect={str(k): str(v) for k, v in (row.get("expect") or {}).items()},
            subject=str(row.get("subject", "")),
            sender=str(row.get("sender", "someone@example.com")),
        )
        for i, row in enumerate(data.get("examples", []), start=1)
    ]

    return Config(
        path=path,
        name=str(data.get("name", path.stem)),
        sources=[_resolve(base, str(p)) for p in paths],
        patterns=list(sources.get("patterns", ["*.eml"])),
        self_addresses={a.strip().lower() for a in data.get("people", {}).get("self_addresses", [])},
        exclude=[a.strip().lower() for a in data.get("people", {}).get("exclude", [])],
        attribute=attribute,
        max_words=int(inputs.get("max_words", 300)),
        strip_quotes=bool(inputs.get("strip_quotes", True)),
        prefilter=inputs.get("prefilter_regex") or None,
        model=str(model.get("name") or DEFAULT_MODEL),
        device=model.get("device"),
        batch_size=int(model.get("batch_size", 8)),
        premise=premise,
        hypothesis_template=hypothesis_template,
        hypotheses=hypotheses,
        hypothesis_aggregation=hyp_agg,
        email_aggregation=email_agg,
        scores=formulas,
        output_dir=_resolve(base, str(data.get("output", {}).get("dir", "output"))),
        examples=examples,
    )
