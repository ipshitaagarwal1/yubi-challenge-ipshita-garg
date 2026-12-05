"""Turn generated calls into sentence-level training examples.

Only *agent* sentences are used (that is what the monitors score). A sentence is positive for a
policy when it overlaps a ground-truth span of that policy in the same turn. Text is normalised
exactly as the monitors see it, and identical (text, label) pairs are merged with a weight so
that repetitive templates do not dominate training time.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from voiceguard.detectors.sentences import sentence_starts
from voiceguard.models import Turn
from voiceguard.normalize import normalize
from voiceguard.sim.generator import GeneratedCall, GenSettings, generate_split


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, sentence)`` over ``text`` using the same boundaries as the detectors."""
    starts = sentence_starts(text)
    ends = [*starts[1:], len(text)]
    return [
        (a, b, text[a:b].strip()) for a, b in zip(starts, ends, strict=True) if text[a:b].strip()
    ]


@dataclass
class Examples:
    texts: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    labels: dict[str, list[int]] = field(default_factory=dict)
    families: list[str] = field(default_factory=list)

    def y(self, policy: str) -> np.ndarray:
        return np.asarray(self.labels[policy], dtype=int)

    def w(self) -> np.ndarray:
        return np.asarray(self.weights, dtype=float)

    def __len__(self) -> int:
        return len(self.texts)


def build_examples(
    calls: list[GeneratedCall], policies: tuple[str, ...], *, merge: bool = True
) -> Examples:
    """Sentence examples from ``calls``. With ``merge`` identical normalised sentences are
    collapsed (weight = count)."""
    rows: Counter[tuple[str, tuple[int, ...], str]] = Counter()
    for call in calls:
        spans: dict[tuple[str, int], list[tuple[int, int]]] = {}
        for v in call.truth.violations:
            if v.policy_id in policies and v.source == "turn_text":
                spans.setdefault((v.policy_id, v.turn_seq), []).append((v.start, v.end))
        for ev in call.events:
            if not isinstance(ev, Turn) or ev.speaker != "agent":
                continue
            # Label on the raw text, then train on the normalised sentence.
            for a, b, sent in split_sentences(ev.text):
                lab = tuple(
                    int(any(s < b and e > a for s, e in spans.get((p, ev.seq), ())))
                    for p in policies
                )
                norm = normalize(sent).text
                if norm:
                    rows[(norm, lab, call.truth.family)] += 1
    out = Examples(labels={p: [] for p in policies})
    for (text, lab, fam), n in sorted(rows.items()):
        out.texts.append(text)
        out.weights.append(float(n if merge else 1))
        out.families.append(fam)
        for p, y in zip(policies, lab, strict=True):
            out.labels[p].append(y)
    return out


def calls_for(split: str, n: int, settings: GenSettings, start: int = 0) -> list[GeneratedCall]:
    return generate_split(split, n, settings, start)
