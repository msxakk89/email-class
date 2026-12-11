"""Score hypotheses with a zero-shot NLI model (Hugging Face transformers).

Each hypothesis is scored independently (multi-label) as P(entailment), e.g. with
MoritzLaurer/deberta-v3-large-zeroshot-v2.0. Both texts come from the config's
[prompt]: the premise template renders each email, and hypothesis_template wraps
each hypothesis. The model takes no other instructions.
"""

from __future__ import annotations

from typing import Any

from email_class.config import Config, Hypothesis
from email_class.emails import Email


class Classifier:
    """Returns, per email, a probability for every hypothesis."""

    def __init__(self, *, model: str, premise: str, hypothesis_template: str,
                 device: str | None = None, batch_size: int = 8) -> None:
        from transformers import pipeline

        self.premise_template = premise
        self.hypothesis_template = hypothesis_template
        self.batch_size = batch_size
        self.identity = f"nli:{model}"
        kwargs: dict[str, Any] = {"model": model}
        if device is not None:
            kwargs["device"] = device
        self._classifier = pipeline("zero-shot-classification", **kwargs)

    def premise(self, email: Email) -> str:
        return render_premise(self.premise_template, email)

    def score(self, emails: list[Email], hypotheses: list[Hypothesis]) -> list[dict[str, float]]:
        labels = [h.text for h in hypotheses]
        by_text = {h.text: h.id for h in hypotheses}
        outputs = self._classifier(
            [self.premise(email) for email in emails],
            candidate_labels=labels,
            hypothesis_template=self.hypothesis_template,
            multi_label=True,
            batch_size=self.batch_size,
            truncation=True,
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        return [
            {by_text[label]: float(score) for label, score in zip(out["labels"], out["scores"])}
            for out in outputs
        ]


def render_premise(template: str, email: Email) -> str:
    """Fill the [prompt] premise placeholders for one email."""
    return template.format(
        subject=email.subject,
        sender=email.sender_name or email.sender,
        sender_name=email.sender_name,
        sender_address=email.sender,
        recipients=", ".join(email.names.get(r) or r for r in email.recipients),
        date=email.date_text,
        body=email.body,
    )


def create_classifier(config: Config) -> Classifier:
    return Classifier(model=config.model, premise=config.premise, hypothesis_template=config.hypothesis_template,
                      device=config.device, batch_size=config.batch_size)
