"""The NLI classifier (with a stand-in pipeline) and the CLI end to end."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pytest

from email_class import cli
from email_class.cli import main
from email_class.config import Hypothesis
from email_class.emails import Email

from conftest import write_eml


class FakeClassifier:
    """Keyword stand-in for the NLI model: "help" / "urgent" mentions score high."""

    calls = 0
    fail_subjects: set[str] = set()

    def __init__(self, *args, **kwargs) -> None:
        self.identity = "fake"

    def score(self, emails: list[Email], hypotheses: list[Hypothesis]) -> list[dict[str, float]]:
        results = []
        for email in emails:
            FakeClassifier.calls += 1
            if email.subject in FakeClassifier.fail_subjects:
                raise RuntimeError("model failed")
            text = f"{email.subject}\n{email.body}".lower()
            support = 0.9 if "help" in text else 0.05
            urgent = 0.8 if "urgent" in text else 0.0
            results.append({h.id: support if h.group == "support" else urgent if h.group == "urgent" else 0.1 for h in hypotheses})
        return results


@pytest.fixture
def fake(monkeypatch):
    FakeClassifier.calls = 0
    FakeClassifier.fail_subjects = set()
    monkeypatch.setattr(cli, "create_classifier", lambda config: FakeClassifier())
    return FakeClassifier


def test_classifier_runs_multilabel_zero_shot(monkeypatch) -> None:
    seen = {}

    def pipeline(task, **kwargs):
        seen.update(task=task, **kwargs)

        def classify(premises, **call):
            seen.update(call, premises=premises)
            return [{"labels": list(reversed(call["candidate_labels"])), "scores": [0.2, 0.9]} for _ in premises]

        return classify

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    from email_class.classifier import Classifier

    hyps = [Hypothesis("U1", "support", "The sender is asking for help."), Hypothesis("F1", "urgent", "Urgent.")]
    email = Email(id="1", path=Path("x"), date=None, sender="a@x.com", sender_name="Ann", recipients=[], names={},
                  subject="Help", body="urgent: export broken")
    classifier = Classifier(model="some/nli-model", premise="{date} | {sender} <{sender_address}>: {subject}\n{body}",
                            hypothesis_template="In this email, {}", batch_size=4)
    assert classifier.score([email], hyps) == [{"F1": 0.2, "U1": 0.9}]
    assert seen["task"] == "zero-shot-classification" and seen["model"] == "some/nli-model"
    assert seen["multi_label"] is True and seen["batch_size"] == 4
    assert seen["hypothesis_template"] == "In this email, {}"
    assert classifier.premise(email) == " | Ann <a@x.com>: Help\nurgent: export broken"


def test_cli_run_resume_report_person_and_check(fake, config_file, tmp_path: Path, capsys) -> None:
    config = config_file()
    mail = tmp_path / "mail"
    write_eml(mail, "e1", sender="Jane <jane@client.com>", to="me@example.com", subject="Help",
              body="The export is broken and it is urgent, please help.", meta_id="P1")
    write_eml(mail, "e2", sender="news@letters.com", to="me@example.com", subject="Weekly news",
              body="Ten tips for gardening.", meta_id="P2")
    write_eml(mail, "e3", sender="me@example.com", to="Bob <bob@corp.com>", subject="Dashboards",
              body="Happy to help with your reports.", meta_id="P3")
    write_eml(mail, "e4", sender="broken@x.com", to="me@example.com", subject="BREAKME",
              body="whatever", meta_id="P4")
    fake.fail_subjects = {"BREAKME"}

    assert main(["run", "-c", str(config)]) == 0
    out = capsys.readouterr().out
    assert "3 people" in out or "4 people" in out
    people_csv = next((tmp_path / "out").glob("test-people-*.csv"))
    rows = list(csv.DictReader(people_csv.open()))
    assert rows[0]["address"] == "jane@client.com"
    assert float(rows[0]["priority"]) == pytest.approx(0.72)
    assert rows[0]["best_urgent"].endswith("| Help")
    bob = next(r for r in rows if r["address"] == "bob@corp.com")
    assert float(bob["any_support"]) == pytest.approx(0.9) and float(bob["priority"]) < 0.2
    assert all(float(r["priority"]) <= float(r["any_support"]) for r in rows)

    # resume: nothing re-scored; failed email retried only on request
    calls = fake.calls
    assert main(["run", "-c", str(config)]) == 0
    assert fake.calls == calls
    fake.fail_subjects = set()
    assert main(["run", "-c", str(config), "--retry-errors"]) == 0
    assert fake.calls == calls + 1

    capsys.readouterr()
    assert main(["person", "-c", str(config), "jane@client.com"]) == 0
    assert "priority 0.72" in capsys.readouterr().out

    assert main(["check", "-c", str(config)]) == 0
    assert "0 expectation(s) not met" in capsys.readouterr().out

    assert main(["scan", "-c", str(config)]) == 0
    assert "4  already scored" in capsys.readouterr().out


def test_prefilter_skips_model_calls(fake, config_file, tmp_path: Path) -> None:
    config = config_file()
    config.write_text(config.read_text().replace("max_words = 50", 'max_words = 50\nprefilter_regex = "help"'))
    write_eml(tmp_path / "mail", "e1", sender="a@x.com", to="me@example.com", subject="Help", body="Please help")
    write_eml(tmp_path / "mail", "e2", sender="b@x.com", to="me@example.com", subject="Lunch", body="Pizza?")
    assert main(["run", "-c", str(config)]) == 0
    assert fake.calls == 1


def test_prompt_shows_rendered_premise_and_hypotheses(config_file, tmp_path: Path, capsys) -> None:
    config = config_file()
    config.write_text(config.read_text().replace('hypothesis_template = "{}"', 'hypothesis_template = "In this email, {}"'))
    assert main(["prompt", "-c", str(config)]) == 0  # defaults to example 1
    out = capsys.readouterr().out
    assert "Subject: \nFrom: someone@example.com\n\nUrgent: the export is broken, please help." in out
    assert "U1  [support]   In this email, The sender is asking for help." in out

    eml = write_eml(tmp_path / "mail", "e1", sender="Jane <jane@client.com>", to="me@example.com",
                    subject="Refresh", body="It failed.\n> quoted old text")
    assert main(["prompt", "-c", str(config), "--email", str(eml)]) == 0
    out = capsys.readouterr().out
    assert "Subject: Refresh\nFrom: Jane\n\nIt failed." in out and "quoted old text" not in out
    assert main(["prompt", "-c", str(config), "--example", "9"]) == 1
