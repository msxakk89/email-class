"""Append-only JSONL store of per-email scores, so runs can stop and resume.

The file name includes a hash of everything that affects scoring (model, prompt,
hypotheses, input settings). Change any of them and a fresh
store is started; the old one stays on disk.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from email_class.config import Config
from email_class.emails import Email


class ScoreStore:
    def __init__(self, config: Config) -> None:
        self.path = config.output_dir / f"scores-{config.name}-{config.scoring_key()}.jsonl"
        self._records: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        record = json.loads(line)
                        self._records[record["id"]] = record  # later lines win

    def __contains__(self, email_id: str) -> bool:
        return email_id in self._records

    def has_result(self, email_id: str) -> bool:
        record = self._records.get(email_id)
        return record is not None and not record.get("error")

    def records(self) -> Iterator[dict[str, Any]]:
        return iter(self._records.values())

    def add(self, email: Email, *, scores: dict[str, float] | None, status: str = "scored", error: str = "") -> None:
        record = {
            "id": email.id,
            "date": email.date_text,
            "sender": email.sender,
            "recipients": email.recipients,
            "names": {k: v for k, v in email.names.items() if v},
            "subject": email.subject,
            "path": str(email.path),
            "status": status,
            "scores": scores or {},
        }
        if error:
            record["error"] = error
        self._records[email.id] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
