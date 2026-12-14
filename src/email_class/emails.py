"""Find, parse and clean emails from local folders of .eml files."""

from __future__ import annotations

import hashlib
import json
import re
from fnmatch import fnmatchcase
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path


@dataclass
class Email:
    id: str
    path: Path
    date: datetime | None
    sender: str
    sender_name: str
    recipients: list[str]
    names: dict[str, str]
    subject: str
    body: str
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def date_text(self) -> str:
        return self.date.strftime("%Y-%m-%d") if self.date else ""


# ------------------------------------------------------------------ discovery
def iter_email_files(sources: Iterable[Path], patterns: Iterable[str]) -> Iterator[Path]:
    patterns = list(patterns)
    for source in sources:
        if source.is_file():
            yield source
            continue
        if not source.is_dir():
            raise FileNotFoundError(f"email source not found: {source}")
        for pattern in patterns:
            yield from sorted(source.rglob(pattern))


# ------------------------------------------------------------------- parsing
class _TextExtractor(HTMLParser):
    _BREAK = {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "table", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style", "head"}:
            self._skip += 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "head"} and self._skip:
            self._skip -= 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    extractor = _TextExtractor()
    try:
        extractor.feed(html)
        extractor.close()
    except Exception:  # malformed HTML: keep what was parsed
        pass
    return "".join(extractor.parts)


def _body_text(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError, AssertionError):
        payload = part.get_payload(decode=True) or b""
        content = payload.decode("utf-8", errors="replace")
    if not isinstance(content, str):
        return ""
    return html_to_text(content) if part.get_content_type() == "text/html" else content


_REPLY_MARKERS = [
    re.compile(r"^\s*On .{0,200}wrote:\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*-{2,}\s*Original Message\s*-{2,}", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*-{2,}\s*Forwarded message\s*-{2,}", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*From:\s.*\n\s*(Sent|Date):\s", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^_{10,}\s*$", re.MULTILINE),
]


def clean_body(text: str, *, strip_quotes: bool = True) -> str:
    """Drop quoted replies, earlier messages in the thread and the signature."""
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    if strip_quotes:
        cut = len(text)
        for marker in _REPLY_MARKERS:
            match = marker.search(text)
            if match and match.start() > 0:
                cut = min(cut, match.start())
        text = text[:cut]
        lines = [line for line in text.split("\n") if not line.lstrip().startswith(">")]
        if "-- " in lines:  # standard signature delimiter
            lines = lines[: lines.index("-- ")]
        text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def truncate_words(text: str, max_words: int) -> str:
    words = text.split(" ")
    if max_words <= 0 or len(text.split()) <= max_words:
        return text
    kept, count = [], 0
    for word in words:
        if word.strip():
            count += 1
        if count > max_words:
            break
        kept.append(word)
    return " ".join(kept).rstrip() + " …"


def _sidecar_metadata(path: Path) -> dict:
    """Optional <name>.metadata.json next to an .eml: {"Payload": {"ID": ..., "Time": ...}}.

    Supplies a stable message ID and a Unix timestamp; without it the Message-ID and
    Date headers are used.
    """
    sidecar = path.with_name(path.name[: -len(path.suffix)] + ".metadata.json")
    if not sidecar.is_file():
        return {}
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8")).get("Payload") or {}
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def parse_email(path: Path, *, max_words: int = 400, strip_quotes: bool = True) -> Email:
    with path.open("rb") as handle:
        message = BytesParser(policy=policy.default).parse(handle)
    meta = _sidecar_metadata(path)

    def header(name: str) -> str:
        try:
            return str(message.get(name, "") or "")
        except Exception:  # malformed header
            return ""

    senders = getaddresses([header("From")])
    sender_name, sender = (senders[0] if senders else ("", ""))
    recipients_raw = getaddresses([header("To"), header("Cc")])
    names = {addr.lower(): name for name, addr in senders + recipients_raw if addr}
    recipients = list(dict.fromkeys(addr.lower() for _name, addr in recipients_raw if "@" in addr))

    date = None
    if meta.get("Time"):
        date = datetime.fromtimestamp(int(meta["Time"]), tz=timezone.utc)
    else:
        try:
            date = parsedate_to_datetime(header("Date"))
        except (TypeError, ValueError):
            date = None

    message_id = str(meta.get("ID") or header("Message-ID").strip() or "")
    if not message_id:
        message_id = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:32]

    body = truncate_words(clean_body(_body_text(message), strip_quotes=strip_quotes), max_words)
    return Email(
        id=message_id,
        path=path,
        date=date,
        sender=sender.lower(),
        sender_name=sender_name,
        recipients=recipients,
        names=names,
        subject=header("Subject").strip(),
        body=body,
        headers={k: header(k) for k in ("List-Unsubscribe", "Auto-Submitted", "Precedence")},
    )


def matches(address: str, patterns: Iterable[str]) -> bool:
    """True if the address equals or matches (shell wildcards: * ?) any pattern."""
    address = address.lower()
    return any(fnmatchcase(address, pattern) for pattern in patterns)


def people_for(email: Email, self_addresses: Iterable[str], attribute: str = "auto",
               exclude: Iterable[str] = ()) -> list[str]:
    """Who an email's signal is attributed to.

    auto: the sender, unless the sender is you (then the recipients). Your own
    addresses and excluded addresses (both may use * wildcards) are never returned.
    """
    self_addresses, exclude = list(self_addresses), list(exclude)
    if attribute == "sender":
        people = [email.sender]
    elif attribute == "recipients":
        people = email.recipients
    else:
        people = email.recipients if matches(email.sender, self_addresses) else [email.sender]
    return [p for p in dict.fromkeys(people)
            if p and "@" in p and not matches(p, self_addresses) and not matches(p, exclude)]
