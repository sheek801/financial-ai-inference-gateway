from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from gateway.contracts.base import Contract, Sha256
from gateway.contracts.llm import Tier


class ArtifactKind(StrEnum):
    PROMPT = "prompt"
    MODEL_CONFIG = "model_config"
    POLICY = "policy"
    PRICING = "pricing"


class RegistryEntry(Contract):
    kind: ArtifactKind
    name: str
    version: int = Field(ge=1)
    canonical_json: str  # a string, because frozen models still allow edits inside a dict
    content_hash: Sha256
    created_at: datetime
    author: str
    change_note: str


class ModelConfig(Contract):
    """Parsed from the `canonical_json` of a MODEL_CONFIG entry."""

    tier: Tier
    provider: Literal["anthropic", "openai", "openai_compatible"]
    model: str
    max_output_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    base_url_env: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class TurnLimits(Contract):
    """Parsed from the `tools` policy."""

    max_model_calls: int
    max_tool_calls: int
    max_tool_result_bytes: int
    turn_deadline_s: float
    session_input_token_cap: int
    pending_action_ttl_s: int


class ArtifactPin(Contract):
    kind: ArtifactKind
    name: str
    version: int
    content_hash: Sha256


class ReleaseManifest(Contract):
    release_id: str
    pins: tuple[ArtifactPin, ...]
    corpus_hash: Sha256
    tool_schema_hash: Sha256
    retrieval_index_hash: Sha256
    embedding_model: str | None = None  # None until dense retrieval lands in M2
    embedding_revision: str | None = None
