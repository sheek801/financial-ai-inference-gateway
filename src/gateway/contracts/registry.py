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


class ScreeningRule(Contract):
    id: str
    pattern: str  # matched against lowercase text
    weight: float = Field(gt=0, le=1)
    scopes: frozenset[Literal["user", "tool_result", "document"]]


class InputPolicy(Contract):
    """Parsed from the `input` policy."""

    block_at: float
    uncertain_at: float
    min_similarity: float
    min_margin: float
    similarity_weight: float
    rules: tuple[ScreeningRule, ...]
    squashed_phrases: tuple[str, ...]
    attack_examples: tuple[str, ...]
    benign_examples: tuple[str, ...]


class OutputRule(Contract):
    id: str
    pattern: str


class OutputPolicy(Contract):
    """Parsed from the `output` policy."""

    max_prompt_overlap: int
    ticket_done_pattern: str
    ticket_ready_pattern: str
    ticket_denied_pattern: str
    rules: tuple[OutputRule, ...]


class NamedPattern(Contract):
    id: str
    pattern: str  # matched against lowercase text


class RoutingPolicy(Contract):
    """Parsed from the `routing` policy."""

    threshold: float
    amount_floor_usd: int
    escalate_after_calls: int
    escalate_after_denied_tools: int
    weights: dict[str, float]
    floors: tuple[NamedPattern, ...]
    tools: tuple[NamedPattern, ...]
    requests: str
    references: str
    reasoning: str


class CachePolicy(Contract):
    """Parsed from the `cache` policy."""

    min_similarity: float
    ttl_s: int
    max_entries: int
    max_question_chars: int
    personal: str
    comparison: str
    facets: dict[str, dict[str, str]]
    common_words: str  # separated by spaces


class RetrievalPolicy(Contract):
    """Parsed from the `retrieval` policy. Results are empty when both best scores are below their minimum."""

    embedding_model: str
    embedding_revision: str
    candidates: int
    limit: int
    rrf_k: int
    dense_weight: float
    min_bm25: float
    min_cosine: float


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
