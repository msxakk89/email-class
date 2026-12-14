"""email-class: classify emails from local folders with a config-defined task.

  email-class scan   -c CONFIG          count emails per source (no model calls)
  email-class check  -c CONFIG          score the config's [[examples]] (sanity check)
  email-class prompt -c CONFIG          print the texts the model sees for one email (no model)
  email-class run    -c CONFIG          score emails (resumable) and write the reports
  email-class report -c CONFIG          rewrite the reports from stored scores only
  email-class person -c CONFIG ADDRESS  show one person's emails and scores
"""

from __future__ import annotations

import argparse
import os
import csv
import re
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from email_class.classifier import create_classifier, render_premise
from email_class.config import Config, ConfigError, load_config
from email_class.emails import Email, iter_email_files, parse_email, people_for
from email_class.scoring import aggregate_people, final_scores, group_scores, people_for_record
from email_class.store import ScoreStore

BATCH = 16
PARALLEL_MIN = 500  # parse smaller mailboxes in one process


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _parse_one(job: tuple[Path, int, bool]) -> tuple[Email | None, str]:
    path, max_words, strip_quotes = job
    try:
        return parse_email(path, max_words=max_words, strip_quotes=strip_quotes), ""
    except Exception as error:  # noqa: BLE001 - one bad file must not stop a run
        return None, f"{path.name}: {error}"


def _load_emails(config: Config, *, limit: int | None = None) -> list[Email]:
    """Parse every email in the sources (in parallel for large mailboxes), newest first."""
    paths = list(iter_email_files(config.sources, config.patterns))
    jobs = [(path, config.max_words, config.strip_quotes) for path in paths]
    workers = min(os.cpu_count() or 1, 16)
    if len(jobs) < PARALLEL_MIN or workers < 2:
        results = map(_parse_one, jobs)
    else:
        _log(f"parsing {len(jobs):,} email files on {workers} processes ...")
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_parse_one, jobs, chunksize=64)
    emails: dict[str, Email] = {}
    failed = 0
    started = time.monotonic()
    try:
        for done, (email, error) in enumerate(results, start=1):
            if email is None:
                failed += 1
                _log(f"  skipped unreadable {error}")
            else:
                emails.setdefault(email.id, email)
            if done % 2000 == 0:
                _log(f"  parsed {done:,}/{len(jobs):,} ({time.monotonic() - started:.0f}s)")
    finally:
        if len(jobs) >= PARALLEL_MIN and workers >= 2:
            pool.shutdown(cancel_futures=True)
    if failed:
        _log(f"{failed} file(s) could not be parsed")
    ordered = sorted(emails.values(), key=lambda e: (e.date.isoformat() if e.date else "", e.id), reverse=True)
    return ordered[:limit] if limit else ordered


def _passes_prefilter(email: Email, pattern: re.Pattern[str] | None) -> bool:
    return pattern is None or bool(pattern.search(f"{email.subject}\n{email.body}"))


def _example_emails(config: Config) -> list[Email]:
    return [
        Email(
            id=f"example-{i}", path=config.path, date=None, sender=ex.sender, sender_name="",
            recipients=[], names={}, subject=ex.subject, body=ex.text,
        )
        for i, ex in enumerate(config.examples, start=1)
    ]


# ---------------------------------------------------------------- commands
def cmd_scan(config: Config, args: argparse.Namespace) -> int:
    pattern = re.compile(config.prefilter, re.IGNORECASE) if config.prefilter else None
    for source in config.sources:
        count = sum(1 for _ in iter_email_files([source], config.patterns))
        print(f"{count:>8,}  {source}")
    emails = _load_emails(config)
    with_people = [e for e in emails if people_for(e, config.self_addresses, config.attribute, config.exclude)]
    people = {p for e in emails for p in people_for(e, config.self_addresses, config.attribute, config.exclude)}
    print(f"{len(emails):>8,}  unique emails ({len(with_people):,} attributable to someone, {len(people):,} people)")
    if pattern:
        print(f"{sum(_passes_prefilter(e, pattern) for e in emails):>8,}  pass prefilter_regex")
    store = ScoreStore(config)
    done = sum(1 for e in emails if store.has_result(e.id))
    print(f"{done:>8,}  already scored with this config ({store.path.name})")
    return 0


def cmd_check(config: Config, args: argparse.Namespace) -> int:
    if not config.examples:
        print("No [[examples]] in the config.")
        return 1
    classifier = create_classifier(config)
    emails = _example_emails(config)
    names = list(config.scores)
    print(f"{'#':>2}  " + "  ".join(f"{n:>9}" for n in names) + "  expected / text")
    mismatches = 0
    for i, (example, scores) in enumerate(zip(config.examples, classifier.score(emails, config.hypotheses)), start=1):
        groups = group_scores(scores, config)
        result = final_scores(groups, config)
        flags = []
        for name, level in example.expect.items():  # a score or a hypothesis group
            value = result.get(name, groups.get(name))
            ok = value is not None and (
                (level == "high" and value >= 0.6) or (level == "medium" and 0.25 <= value < 0.8) or (level == "low" and value < 0.4)
            )
            flags.append(f"{name}={level}{'' if ok else ' ✗'}")
            mismatches += not ok
        print(f"{i:>2}  " + "  ".join(f"{result[n]:>9.2f}" for n in names) + f"  [{', '.join(flags)}] {example.text[:70]}")
    print(f"\n{mismatches} expectation(s) not met (high ≥ 0.6, medium 0.25–0.8, low < 0.4).")
    return 0


def cmd_prompt(config: Config, args: argparse.Namespace) -> int:
    if args.email:
        email = parse_email(Path(args.email), max_words=config.max_words, strip_quotes=config.strip_quotes)
        source = str(args.email)
    elif args.example or config.examples:
        number = args.example or 1
        if not 1 <= number <= len(config.examples):
            raise ValueError(f"--example must be between 1 and {len(config.examples)}")
        email, source = _example_emails(config)[number - 1], f"[[examples]] #{number}"
    else:
        path = next(iter_email_files(config.sources, config.patterns), None)
        if path is None:
            raise ValueError("no emails found in [sources] and no [[examples]]; use --email PATH")
        email = parse_email(path, max_words=config.max_words, strip_quotes=config.strip_quotes)
        source = str(path)

    premise = render_premise(config.premise, email)
    rule = "-" * 72
    print(f"Email: {source}")
    print(f"Model: {config.model}\n")
    print(f"PREMISE ({len(premise.split())} words; the model reads about 512 tokens of premise + hypothesis)")
    print(rule)
    print(premise)
    print(rule)
    print(f"\nHYPOTHESES ({len(config.hypotheses)}). Each is scored separately, as the pair "
          "(premise above, hypothesis):")
    id_width = max(len(h.id) for h in config.hypotheses)
    group_width = max(len(h.group) for h in config.hypotheses) + 2
    for h in config.hypotheses:
        print(f"  {h.id:<{id_width}}  {'[' + h.group + ']':<{group_width}}  {config.hypothesis_template.replace('{}', h.text)}")
    return 0


def cmd_run(config: Config, args: argparse.Namespace) -> int:
    emails = _load_emails(config, limit=args.limit)
    store = ScoreStore(config)
    pattern = re.compile(config.prefilter, re.IGNORECASE) if config.prefilter else None
    todo, skipped = [], 0
    for email in emails:
        if not people_for(email, config.self_addresses, config.attribute, config.exclude):
            continue
        if store.has_result(email.id) or (email.id in store and not args.retry_errors):
            continue
        if not _passes_prefilter(email, pattern):
            store.add(email, scores={}, status="prefiltered")
            skipped += 1
            continue
        todo.append(email)
    _log(f"{len(emails):,} email(s); {len(todo):,} to score with {config.model}"
         + (f"; {skipped:,} prefiltered out" if skipped else ""))
    _log(f"scores stored in {store.path}")

    if todo:
        classifier = create_classifier(config)
        started, done, errors = time.monotonic(), 0, 0
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            try:
                results = classifier.score(batch, config.hypotheses)
                for email, scores in zip(batch, results):
                    store.add(email, scores=scores)
            except KeyboardInterrupt:
                raise
            except Exception:  # retry one by one so one bad email doesn't lose the batch
                for email in batch:
                    try:
                        store.add(email, scores=classifier.score([email], config.hypotheses)[0])
                    except Exception as error:  # noqa: BLE001
                        errors += 1
                        store.add(email, scores={}, status="error", error=str(error)[:300])
            done += len(batch)
            elapsed = time.monotonic() - started
            eta = elapsed / done * (len(todo) - done)
            _log(f"  {done:,}/{len(todo):,}  {done / elapsed:.2f}/s  eta {eta / 60:.0f} min"
                 + (f"  errors {errors}" if errors else ""))
    return cmd_report(config, args)


def cmd_report(config: Config, args: argparse.Namespace) -> int:
    store = ScoreStore(config)
    records = list(store.records())
    if not records:
        print(f"No stored scores yet ({store.path}). Run: email-class run -c {config.path}")
        return 1
    people = aggregate_people(records, config)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    people_csv = out_dir / f"{config.name}-people-{stamp}.csv"
    emails_csv = out_dir / f"{config.name}-emails-{stamp}.csv"
    names, groups = list(config.scores), config.groups

    with people_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["address", "name", *names, *groups, "emails", "first", "last", *[f"best_{g}" for g in groups]])
        for p in people:
            writer.writerow([
                p.address, p.name, *[f"{p.scores[n]:.3f}" for n in names], *[f"{p.groups[g]:.3f}" for g in groups],
                p.emails, p.first, p.last, *[p.evidence.get(g, (0, ""))[1] for g in groups],
            ])
    with emails_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "sender", "subject", *names, *groups, "status", "people", "id", "path"])
        rows = []
        for r in records:
            g = group_scores(r.get("scores") or {}, config)
            s = final_scores(g, config)
            rows.append((s, g, r))
        rows.sort(key=lambda row: tuple(-row[0][n] for n in names))
        for s, g, r in rows:
            writer.writerow([
                r.get("date", ""), r.get("sender", ""), r.get("subject", ""),
                *[f"{s[n]:.3f}" for n in names], *[f"{g[x]:.3f}" for x in groups],
                r.get("status", ""), ";".join(people_for_record(r, config)), r["id"], r.get("path", ""),
            ])

    statuses: dict[str, int] = {}
    for r in records:
        statuses[r.get("status", "scored")] = statuses.get(r.get("status", "scored"), 0) + 1
    print(f"{len(records):,} email(s) stored ({', '.join(f'{k} {v:,}' for k, v in sorted(statuses.items()))}); "
          f"{len(people):,} people.")
    print(f"People: {people_csv}\nEmails: {emails_csv}\n")
    top = args.top if hasattr(args, "top") else 20
    print(f"Top {top} by {names[0]}:")
    for p in people[:top]:
        values = "  ".join(f"{n} {p.scores[n]:.2f}" for n in names)
        print(f"  {values}  {p.address}  {p.name}")
    return 0


def cmd_person(config: Config, args: argparse.Namespace) -> int:
    store = ScoreStore(config)
    address = args.address.lower()
    rows = [r for r in store.records() if address in people_for_record(r, config)]
    if not rows:
        print(f"No stored emails attributed to {address}.")
        return 1
    names = list(config.scores)
    rows.sort(key=lambda r: r.get("date", ""), reverse=True)
    for r in rows:
        scores = r.get("scores") or {}
        g = group_scores(scores, config)
        s = final_scores(g, config)
        print(f"{r.get('date', ''):10}  " + "  ".join(f"{n} {s[n]:.2f}" for n in names) + f"  {r.get('subject', '')[:70]}")
        if args.verbose:
            print("            " + "  ".join(f"{k} {v:.2f}" for k, v in scores.items()))
    return 0


# -------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="email-class", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-c", "--config", required=True, help="path to the TOML config")
        return p

    add("scan", "count emails and stored scores")
    add("check", "score the config's examples")
    prompt = add("prompt", "print the premise and hypotheses the model sees for one email (no model call)")
    which = prompt.add_mutually_exclusive_group()
    which.add_argument("--email", metavar="PATH", help="an .eml file (default: example 1, else the first email found)")
    which.add_argument("--example", type=int, metavar="N", help="the config's Nth [[examples]] entry")
    run = add("run", "score emails and write reports")
    run.add_argument("--limit", type=int, help="only the N most recent emails (for a trial run)")
    run.add_argument("--retry-errors", action="store_true", help="re-score emails that failed before")
    run.add_argument("--top", type=int, default=20)
    report = add("report", "write reports from stored scores")
    report.add_argument("--top", type=int, default=20)
    person = add("person", "show one person's emails")
    person.add_argument("address")
    person.add_argument("-v", "--verbose", action="store_true", help="show every hypothesis score")
    return parser


COMMANDS = {"scan": cmd_scan, "check": cmd_check, "prompt": cmd_prompt, "run": cmd_run, "report": cmd_report, "person": cmd_person}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        return COMMANDS[args.command](config, args)
    except KeyboardInterrupt:
        _log("Interrupted; scores so far are saved. Run the same command again to resume.")
        return 130
    except (ConfigError, FileNotFoundError, RuntimeError, ValueError) as error:
        _log(f"ERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
