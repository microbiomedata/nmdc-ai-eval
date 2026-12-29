"""Shared Pydantic base model configuration."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Adds a base model_config forbidding extra fields
    This only applies to models inheriting from StrictModel
    and has no bearing on AI models used in evaluations.
    """

    model_config = ConfigDict(extra="forbid")
