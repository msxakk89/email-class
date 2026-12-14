"""Roll hypothesis scores up into groups, people and final scores."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from email_class.config import Config
from email_class.emails import people_for


def _aggregate(values: list[float], how: str) -> float:
    if not values:
        return 0.0
    if how == "max":
        return max(values)
    if how == "min":
        return min(values)
    return sum(values) / len(values)


def group_scores(scores: Mapping[str, float], config: Config) -> dict[str, float]:
    """Per email: combine the hypotheses of each group (default: max = any wording counts)."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for h in config.hypotheses:
        if h.id in scores:
            grouped[h.group].append(float(scores[h.id]))
    return {group: _aggregate(grouped.get(group, []), config.hypothesis_aggregation) for group in config.groups}


def final_scores(groups: Mapping[str, float], config: Config) -> dict[str, float]:
    values = dict(groups)
    out = {}
    for name, formula in config.scores.items():
        values[name] = out[name] = formula.evaluate(values)
    return out


@dataclass
class Person:
    address: str
    name: str = ""
    emails: int = 0
    first: str = ""
    last: str = ""
    group_values: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    evidence: dict[str, tuple[float, str]] = field(default_factory=dict)
    groups: dict[str, float] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)


def aggregate_people(records: Iterable[Mapping[str, Any]], config: Config) -> list[Person]:
    people: dict[str, Person] = {}
    for record in records:
        groups = group_scores(record.get("scores") or {}, config)
        for address in people_for_record(record, config):
            person = people.setdefault(address, Person(address))
            person.name = person.name or (record.get("names") or {}).get(address, "")
            person.emails += 1
            date = record.get("date") or ""
            if date:
                person.first = min(person.first or date, date)
                person.last = max(person.last, date)
            for group, value in groups.items():
                person.group_values[group].append(value)
                if value > person.evidence.get(group, (-1.0, ""))[0]:
                    person.evidence[group] = (value, f"{date} | {record.get('subject', '')}")
    for person in people.values():
        person.groups = {
            group: _aggregate(person.group_values.get(group, []), config.email_aggregation)
            for group in config.groups
        }
        person.scores = final_scores(person.groups, config)
    order = list(config.scores)
    return sorted(
        people.values(),
        key=lambda p: tuple(-p.scores[name] for name in order) + (p.address,),
    )


def people_for_record(record: Mapping[str, Any], config: Config) -> list[str]:
    class _View:  # minimal Email-like view of a cached record
        sender = str(record.get("sender") or "")
        recipients = list(record.get("recipients") or [])

    return people_for(_View(), config.self_addresses, config.attribute, config.exclude)  # type: ignore[arg-type]
