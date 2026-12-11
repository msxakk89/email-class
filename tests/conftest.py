from __future__ import annotations

import json
from pathlib import Path

import pytest

CONFIG = """
name = "test"

[sources]
paths = ["mail"]

[people]
self_addresses = ["me@example.com"]

[input]
max_words = 50

[output]
dir = "out"

[model]
name = "test-model"
batch_size = 4

[prompt]
premise = '''
Subject: {subject}
From: {sender}

{body}
'''
hypothesis_template = "{}"

[[hypotheses]]
id = "U1"
group = "support"
text = "The sender is asking for help."
[[hypotheses]]
id = "U2"
group = "support"
text = "This email reports a problem."
[[hypotheses]]
id = "F1"
group = "urgent"
text = "The problem is urgent."
[[hypotheses]]
id = "G1"
group = "customer"
text = "The sender is a paying customer."

[scoring.scores]
priority = "support * max(customer, urgent)"
any_support = "support"

[[examples]]
text = "Urgent: the export is broken, please help."
expect = { any_support = "high", priority = "high" }
"""


def write_eml(folder: Path, name: str, *, sender: str, to: str, subject: str, body: str,
              date: str = "Mon, 07 Dec 2026 10:00:00 +0000", meta_id: str | None = None,
              html: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    content_type = "text/html" if html else "text/plain"
    raw = (
        f"From: {sender}\r\nTo: {to}\r\nSubject: {subject}\r\nDate: {date}\r\n"
        f"Message-ID: <{name}@example.com>\r\nMIME-Version: 1.0\r\n"
        f"Content-Type: {content_type}; charset=utf-8\r\n\r\n{body}\r\n"
    )
    path = folder / f"{name}.eml"
    path.write_bytes(raw.encode("utf-8"))
    if meta_id:
        (folder / f"{name}.metadata.json").write_text(
            json.dumps({"Payload": {"ID": meta_id, "Time": 1765100000}}), encoding="utf-8"
        )
    return path


@pytest.fixture
def config_file(tmp_path: Path):
    def make() -> Path:
        path = tmp_path / "task.toml"
        path.write_text(CONFIG, encoding="utf-8")
        return path

    return make
