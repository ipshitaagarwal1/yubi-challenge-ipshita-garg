"""Assistive semantic classifier. It can add findings; deterministic rules always win."""

from voiceguard.semantic.model import ModelScorer, SemanticModel, train_scorer

__all__ = ["ModelScorer", "SemanticModel", "train_scorer"]
