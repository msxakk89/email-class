from __future__ import annotations

from pathlib import Path

import pytest

from email_class.config import ConfigError, load_config
from email_class.emails import clean_body, html_to_text, parse_email, people_for, truncate_words
from email_class.formula import Formula, FormulaError
from email_class.scoring import aggregate_people, final_scores, group_scores

from conftest import write_eml


# ------------------------------------------------------------------ formula
def test_formula_evaluates_and_rejects_unsafe_input() -> None:
    f = Formula("support * max(customer, urgent)", allowed={"support", "customer", "urgent"})
    assert f.evaluate({"support": 0.5, "customer": 0.2, "urgent": 0.8}) == pytest.approx(0.4)
    assert Formula("mean(a, b) - 0.1", allowed={"a", "b"}).evaluate({"a": 1, "b": 0.5}) == pytest.approx(0.65)
    for bad in ("__import__('os')", "a.b", "unknown + 1", "a ** 2", "max()"):
        with pytest.raises(FormulaError):
            Formula(bad, allowed={"a"})


# ------------------------------------------------------------------- config
def test_config_loads_resolves_paths_and_defaults(config_file) -> None:
    config = load_config(config_file())
    assert config.sources == [config.path.parent / "mail"]
    assert config.groups == ["support", "urgent", "customer"]
    assert list(config.scores) == ["priority", "any_support"]
    assert config.self_addresses == {"me@example.com"}
    assert (config.model, config.batch_size, config.device) == ("test-model", 4, None)
    assert config.premise == "Subject: {subject}\nFrom: {sender}\n\n{body}"
    assert config.hypothesis_template == "{}"


def test_config_errors_are_explicit(tmp_path: Path, config_file) -> None:
    text = config_file().read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace('priority = "support * max(customer, urgent)"', 'priority = "support * nope"'))
    with pytest.raises(FormulaError, match="unknown name 'nope'"):
        load_config(bad)
    bad.write_text(text.replace("From: {sender}", "From: {author}"))
    with pytest.raises(ConfigError, match="unknown placeholder"):
        load_config(bad)
    bad.write_text(text.replace('hypothesis_template = "{}"', 'hypothesis_template = "This email: none"'))
    with pytest.raises(ConfigError, match="must contain"):
        load_config(bad)
    bad.write_text(text.replace('hypothesis_template = "{}"', ""))
    with pytest.raises(ConfigError, match="hypothesis_template"):
        load_config(bad)
    bad.write_text(text.replace('name = "test-model"', 'backend = "llm"\nname = "test-model"'))
    with pytest.raises(ConfigError, match="NLI"):
        load_config(bad)


def test_scoring_key_changes_with_prompt_or_hypotheses(tmp_path: Path, config_file) -> None:
    path = config_file()
    key = load_config(path).scoring_key()
    path.write_text(path.read_text().replace("The sender is asking for help.", "The sender builds Power BI reports."))
    key2 = load_config(path).scoring_key()
    assert key2 != key
    path.write_text(path.read_text().replace("From: {sender}", "From: {sender_address}"))
    assert load_config(path).scoring_key() != key2


# ------------------------------------------------------------------- emails
def test_clean_body_drops_quotes_thread_and_signature() -> None:
    text = "Refresh failed again.\n> old quoted line\n-- \nJane\nCEO\n"
    assert clean_body(text) == "Refresh failed again."
    thread = "New point here.\n\nOn Mon, 7 Dec 2026 at 10:00, Bob <b@x.com> wrote:\n> earlier"
    assert clean_body(thread) == "New point here."
    outlook = "Thanks!\n\nFrom: Bob\nSent: Monday\nTo: Jane\nSubject: old"
    assert clean_body(outlook) == "Thanks!"


def test_html_and_truncation() -> None:
    assert "Hello" in html_to_text("<html><style>p{}</style><p>Hello</p><p>World</p></html>")
    assert "p{}" not in html_to_text("<style>p{}</style><p>Hi</p>")
    assert truncate_words("one two three four", 2) == "one two …"


def test_parse_email_uses_sidecar_metadata_and_cleans(tmp_path: Path) -> None:
    path = write_eml(tmp_path, "a", sender="Jane Doe <Jane@Client.com>", to="me@example.com, Bob <bob@client.com>",
                     subject="Refresh", body="<p>The refresh failed.</p>", meta_id="MSG1", html=True)
    email = parse_email(path)
    assert email.id == "MSG1"
    assert email.sender == "jane@client.com" and email.sender_name == "Jane Doe"
    assert email.recipients == ["me@example.com", "bob@client.com"]
    assert email.body == "The refresh failed."
    assert email.date_text == "2025-12-07"  # from the metadata timestamp


def test_people_attribution() -> None:
    class E:
        sender = "jane@client.com"
        recipients = ["me@example.com", "bob@client.com"]

    me = {"me@example.com"}
    assert people_for(E(), me) == ["jane@client.com"]
    E.sender = "me@example.com"
    assert people_for(E(), me) == ["bob@client.com"]  # your own sent mail → recipients
    assert people_for(E(), me, "sender") == []
    E.sender = "alerts@x.com"
    assert people_for(E(), {"*@example.com"}) == ["alerts@x.com"]  # wildcard self address
    assert people_for(E(), me, exclude=["alerts@*"]) == []
    E.sender = "Me@Example.com"
    assert people_for(E(), {"*@example.com"}, exclude=["bob@*"]) == []


# ------------------------------------------------------------------ scoring
def test_group_and_person_aggregation(config_file) -> None:
    config = load_config(config_file())
    groups = group_scores({"U1": 0.2, "U2": 0.9, "F1": 0.5, "G1": 0.1}, config)
    assert groups == {"support": 0.9, "urgent": 0.5, "customer": 0.1}
    assert final_scores(groups, config) == {"priority": pytest.approx(0.45), "any_support": 0.9}

    records = [  # help in one email, urgency in another: still counts
        {"sender": "a@x.com", "date": "2026-01-01", "subject": "Help", "scores": {"U1": 0.9, "U2": 0.1, "F1": 0.0, "G1": 0.0}},
        {"sender": "a@x.com", "date": "2026-02-01", "subject": "Urgent", "scores": {"U1": 0.1, "U2": 0.1, "F1": 0.8, "G1": 0.0}},
        {"sender": "b@x.com", "date": "2026-01-05", "subject": "Hi", "scores": {"U1": 0.3, "U2": 0.0, "F1": 0.0, "G1": 0.0}},
        {"sender": "me@example.com", "recipients": ["c@x.com"], "date": "2026-03-01", "subject": "Sent",
         "scores": {"U1": 0.6, "U2": 0.0, "F1": 0.0, "G1": 0.6}},
    ]
    people = aggregate_people(records, config)
    assert [p.address for p in people] == ["a@x.com", "c@x.com", "b@x.com"]
    a = people[0]
    assert a.scores == {"priority": pytest.approx(0.72), "any_support": 0.9}
    assert a.evidence["urgent"][1] == "2026-02-01 | Urgent"
    assert (a.emails, a.first, a.last) == (2, "2026-01-01", "2026-02-01")
    assert all(p.scores["priority"] <= p.scores["any_support"] for p in people)
