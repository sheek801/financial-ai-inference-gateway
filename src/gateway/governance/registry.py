"""Versioned prompts, models, policies and prices, pinned by a release.

`python -m gateway.governance.registry pin r002` pins the newest version of each artifact.
Published files are never edited: the hashes in the release would stop matching and startup would fail.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gateway.contracts.llm import Tier, ToolSpec
from gateway.contracts.registry import (
    ArtifactKind,
    ArtifactPin,
    CachePolicy,
    InputPolicy,
    ModelConfig,
    OutputPolicy,
    RegistryEntry,
    ReleaseManifest,
    RetrievalPolicy,
    RoutingPolicy,
    TurnLimits,
)
from gateway.governance.hashing import canonical_json, sha256_json
from gateway.governance.pricing import PriceBook

_DIRECTORIES = {
    ArtifactKind.PROMPT: "prompts",
    ArtifactKind.MODEL_CONFIG: "models",
    ArtifactKind.POLICY: "policies",
    ArtifactKind.PRICING: "pricing",
}


_INDEX_VERSION = "hybrid/2"


class RegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Release:
    release_id: str
    system_prompt: str
    models: dict[Tier, ModelConfig]
    limits: TurnLimits
    input_policy: InputPolicy
    output_policy: OutputPolicy
    retrieval: RetrievalPolicy
    routing: RoutingPolicy
    cache: CachePolicy
    prices: PriceBook
    prompt_hash: str
    policy_hash: str
    model_config_hash: str
    corpus_hash: str
    tool_schema_hash: str
    retrieval_index_hash: str


def retrieval_index_hash(keyword_index_hash: str, policy: RetrievalPolicy) -> str:
    return sha256_json(
        [_INDEX_VERSION, keyword_index_hash, policy.embedding_model, policy.embedding_revision]
    )


def tool_schema_hash(tools: tuple[ToolSpec, ...]) -> str:
    return sha256_json([t.model_dump(mode="json") for t in tools])


def load_entry(root: Path, kind: ArtifactKind, name: str, version: int) -> RegistryEntry:
    path = root / _DIRECTORIES[kind] / name / f"v{version}.yaml"
    if not path.exists():
        raise RegistryError(f"{path} does not exist")
    raw = yaml.safe_load(path.read_text())
    if (raw["kind"], raw["name"], raw["version"]) != (kind.value, name, version):
        raise RegistryError(f"{path} does not match its location")
    content = canonical_json(raw["content"])
    return RegistryEntry(
        kind=kind,
        name=name,
        version=version,
        canonical_json=content,
        content_hash=sha256_json([kind.value, name, content]),
        created_at=raw["created_at"],
        author=raw["author"],
        change_note=raw["change_note"],
    )


def load_release(
    root: Path, release_id: str, *, corpus_hash: str, keyword_index_hash: str, tools: tuple[ToolSpec, ...]
) -> Release:
    path = root / "releases" / f"{release_id}.yaml"
    if not path.exists():
        raise RegistryError(f"{path} does not exist")
    manifest = ReleaseManifest.model_validate(yaml.safe_load(path.read_text()))
    if manifest.release_id != release_id:
        raise RegistryError(f"{path} does not match its location")

    actual = {
        "corpus_hash": corpus_hash,
        "tool_schema_hash": tool_schema_hash(tools),
    }
    for field, value in actual.items():
        if getattr(manifest, field) != value:
            raise RegistryError(f"{field} does not match release {release_id}; publish a new release")

    entries: dict[ArtifactKind, dict[str, RegistryEntry]] = {kind: {} for kind in ArtifactKind}
    for pin in manifest.pins:
        entry = load_entry(root, pin.kind, pin.name, pin.version)
        if entry.content_hash != pin.content_hash:
            raise RegistryError(
                f"{pin.kind.value}/{pin.name} v{pin.version} was edited after release {release_id}"
            )
        entries[pin.kind][pin.name] = entry

    def content(kind: ArtifactKind, name: str) -> Any:
        if name not in entries[kind]:
            raise RegistryError(f"release {release_id} pins no {kind.value}/{name}")
        return json.loads(entries[kind][name].canonical_json)

    def combined(kind: ArtifactKind) -> str:
        return sha256_json(sorted((n, e.content_hash) for n, e in entries[kind].items()))

    retrieval = RetrievalPolicy.model_validate(content(ArtifactKind.POLICY, "retrieval"))
    pinned = (manifest.embedding_model, manifest.embedding_revision)
    if pinned != (retrieval.embedding_model, retrieval.embedding_revision):
        raise RegistryError(f"release {release_id} and its retrieval policy name different embedding models")
    index_hash = retrieval_index_hash(keyword_index_hash, retrieval)
    if index_hash != manifest.retrieval_index_hash:
        raise RegistryError(
            f"retrieval_index_hash does not match release {release_id}; publish a new release"
        )

    models = {t: ModelConfig.model_validate(content(ArtifactKind.MODEL_CONFIG, t.value)) for t in Tier}
    if any(config.tier is not tier for tier, config in models.items()):
        raise RegistryError("a model config is filed under the wrong tier")
    prices = PriceBook(
        f"default@v{entries[ArtifactKind.PRICING]['default'].version}",
        content(ArtifactKind.PRICING, "default"),
    )
    for config in models.values():
        prices.require(config.model)
    return Release(
        release_id=release_id,
        system_prompt=content(ArtifactKind.PROMPT, "agent_system")["text"],
        models=models,
        limits=TurnLimits.model_validate(content(ArtifactKind.POLICY, "tools")),
        input_policy=InputPolicy.model_validate(content(ArtifactKind.POLICY, "input")),
        output_policy=OutputPolicy.model_validate(content(ArtifactKind.POLICY, "output")),
        retrieval=retrieval,
        routing=RoutingPolicy.model_validate(content(ArtifactKind.POLICY, "routing")),
        cache=CachePolicy.model_validate(content(ArtifactKind.POLICY, "cache")),
        prices=prices,
        prompt_hash=combined(ArtifactKind.PROMPT),
        policy_hash=combined(ArtifactKind.POLICY),
        model_config_hash=combined(ArtifactKind.MODEL_CONFIG),
        corpus_hash=corpus_hash,
        tool_schema_hash=actual["tool_schema_hash"],
        retrieval_index_hash=index_hash,
    )


def pin(
    root: Path, release_id: str, *, corpus_hash: str, keyword_index_hash: str, tools: tuple[ToolSpec, ...]
) -> Path:
    target = root / "releases" / f"{release_id}.yaml"
    if target.exists():
        raise RegistryError(f"{release_id} is already published")
    pins = []
    for kind, directory in _DIRECTORIES.items():
        for folder in sorted(p for p in (root / directory).iterdir() if p.is_dir()):
            version = max(int(p.stem[1:]) for p in folder.glob("v*.yaml"))
            entry = load_entry(root, kind, folder.name, version)
            pins.append(
                ArtifactPin(kind=kind, name=folder.name, version=version, content_hash=entry.content_hash)
            )
    retrieval = max((p for p in pins if p.name == "retrieval"), key=lambda p: p.version)
    policy = RetrievalPolicy.model_validate_json(
        load_entry(root, ArtifactKind.POLICY, "retrieval", retrieval.version).canonical_json
    )
    manifest = ReleaseManifest(
        release_id=release_id,
        pins=tuple(pins),
        corpus_hash=corpus_hash,
        tool_schema_hash=tool_schema_hash(tools),
        retrieval_index_hash=retrieval_index_hash(keyword_index_hash, policy),
        embedding_model=policy.embedding_model,
        embedding_revision=policy.embedding_revision,
    )
    target.write_text(yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False))
    return target


def main(argv: list[str]) -> int:
    from gateway.retrieval.bm25 import Bm25Index
    from gateway.retrieval.corpus import corpus_hash, load_corpus
    from gateway.settings import Settings
    from gateway.tools.schemas import TOOL_SPECS

    if len(argv) != 2 or argv[0] != "pin":
        print(__doc__)
        return 2
    settings = Settings.from_env()
    chunks = load_corpus(settings.corpus_dir)
    index = Bm25Index(chunks)
    print(
        pin(
            settings.registry_dir,
            argv[1],
            corpus_hash=corpus_hash(chunks),
            keyword_index_hash=index.content_hash,
            tools=TOOL_SPECS,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
