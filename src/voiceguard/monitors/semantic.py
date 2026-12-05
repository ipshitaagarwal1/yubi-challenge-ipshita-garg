"""Semantic scorer interface. A scorer can only *add* findings; it can never clear a rule hit.

The real classifier lives in ``voiceguard.semantic`` (Phase 7). Until then, and whenever the
model is disabled, :class:`NullScorer` returns no scores, so the deterministic rules alone decide.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class SemanticScorer(Protocol):
    def score(self, text: str) -> Mapping[str, float]:
        """Probability per policy id (``{"P05": 0.91, ...}``) that ``text`` violates it."""
        ...


class NullScorer:
    def score(self, text: str) -> Mapping[str, float]:
        return {}
