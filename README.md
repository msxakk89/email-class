# Local email classification using zero-shot Natural Language Inference 

Classify the people in a local mailbox export with a zero-shot NLI model
(default `MoritzLaurer/deberta-v3-large-zeroshot-v2.0`). The whole task (sources,
model, prompt, criteria and scoring) is defined in one TOML config. Each criterion is a
hypothesis, scored per email as P(entailment). Hypotheses are grouped and
aggregated per person, then final scores are computed from formulas. Runs can be
stopped and resumed.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only machines
```

## Classify

1. **Config:** `cp configs/example.toml configs/my-task.toml` (git-ignored). Set the
   `[sources] paths` (folders of `.eml` files), `[people] self_addresses` (your side;
   `*` wildcards work), `[people] exclude` (automated senders) and `[output] dir`.
2. **Prompt:** the model compares two texts, the premise (the email) and the
   hypothesis (a criterion). `[prompt]` defines both; nothing is hard-coded.
   ```toml
   [prompt]
   premise = '''
   Subject: {subject}
   From: {sender}

   {body}
   '''
   hypothesis_template = "{}"   # {} = the hypothesis text, e.g. "In this email, {}"
   ```
   Premise placeholders: `{subject}` `{sender}` `{sender_name}` `{sender_address}`
   `{recipients}` `{date}` `{body}`. Keep the premise short: the model reads about
   512 tokens.
   To see exactly what the model will get, run `prompt`. It prints the rendered
   premise and every hypothesis, without loading the model.
3. **Hypotheses:** for each idea (group), write 2–3 short, concrete, positive
   statements about the email or its sender. Avoid negations and compound sentences.
   ```toml
   [[hypotheses]]
   id = "S1"
   group = "support"
   text = "The sender is asking for help with a problem."
   ```
4. **Scores:** combine the groups with formulas: `*` = both needed, `max()` = either
   is enough, `mean()` = softer. Group scores are taken as the max across a person's
   emails, so the evidence can come from different emails.
   ```toml
   [scoring.scores]
   support_customer = "support * customer"
   support_any = "support"
   ```
5. **Check:** add `[[examples]]` with an expected level for each score (or group), then run
   `check`. High is ≥ 0.6, medium is 0.25–0.8 and low is < 0.4. Reword the hypotheses
   (or adjust the prompt) until the expectations are met.
6. **Trial run:** `run --limit 200`, then read the top of the people CSV. For someone
   who ranks too low, `person -v` shows which hypothesis missed them.
7. **Full run:** `run`. Stop with Ctrl+C and rerun the same command to continue.

## Commands, one by one

```bash
C=configs/my-task.toml

# 1. Install the model libraries (once; the CPU build of torch first on CPU-only machines)
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e .

# 2. See what's in the mailbox (no model): emails, and how many count towards a person
#    (only those are scored). Tune [people] self_addresses / exclude until this looks right.
.venv/bin/email-class scan -c $C

# 3. Preview what the model sees (no model)
.venv/bin/email-class prompt -c $C                         # example 1
.venv/bin/email-class prompt -c $C --example 6             # any [[examples]] entry
.venv/bin/email-class prompt -c $C --email "/path/to/message.eml"

# 4. Sanity-check the [[examples]] (the first run downloads the model); all should match
.venv/bin/email-class check -c $C

# 5. Trial on the newest 200 emails. Full-run time ≈ (emails counting towards a person,
#    from scan) / (emails per second shown here). Check the top of the list for your own
#    side or automated senders and add them to [people].
time .venv/bin/email-class run -c $C --limit 200

# 6. Look into one person: every hypothesis score for each of their emails
.venv/bin/email-class person -c $C jane@example.com -v

# 7. Full run (Ctrl+C to stop; rerun to resume), then retry failures
.venv/bin/email-class run -c $C
.venv/bin/email-class run -c $C --retry-errors

# 8. Rebuild the CSV reports after changing only [scoring] or [people] (no model)
.venv/bin/email-class report -c $C
```

## Preview the prompt

`prompt` prints what the model sees for one email: the cleaned, truncated premise
and every hypothesis with the template applied. It doesn't load the model.

```bash
.venv/bin/email-class prompt -c $C                       # first [[examples]] entry
.venv/bin/email-class prompt -c $C --example 6           # the 6th [[examples]] entry
.venv/bin/email-class prompt -c $C --email path/to/x.eml # a real email
```

Edit `[prompt]`, check the result with `prompt`, then run `check` to see the scores.
Above about 300 words, the model (about 512 tokens) may not read the end of the premise.

## Output

Results are written to `output.dir`:
- `<name>-people-<time>.csv`: one row per person, sorted by the first score, with the
  date and subject of the email behind each group score (`best_<group>`).
- `<name>-emails-<time>.csv`: one row per email.

Treat the scores as a ranking: read from the top rather than applying a cut-off.
Outputs contain email metadata, so keep them out of public repositories.

## Notes

- Changing the model, the prompt, the hypotheses or the input settings starts a
  new score store, so emails are scored again. After changing only `[scoring]` or
  `[people]`, run `report` (and `run` if more emails now count towards someone).
- Slow on a CPU: set `prefilter_regex` (emails that don't match get 0), or use
  `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`.
- Every option is documented in [`configs/example.toml`](configs/example.toml).
- Tests: `.venv/bin/pip install -e ".[dev]" && .venv/bin/python -m pytest`
