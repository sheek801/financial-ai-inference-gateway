import re
import shutil
from decimal import Decimal

import pytest

from gateway.contracts.llm import Tier, TokenUsage
from gateway.governance.registry import RegistryError, load_release, pin
from gateway.providers.anthropic import check_config
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import corpus_hash, load_corpus
from gateway.settings import Settings
from gateway.tools.schemas import TOOL_SPECS


@pytest.fixture
def registry(tmp_path):
    settings = Settings(data_dir=tmp_path)
    chunks = load_corpus(settings.corpus_dir)
    root = tmp_path / "registry"
    shutil.copytree(settings.registry_dir, root)
    hashes = {
        "corpus_hash": corpus_hash(chunks),
        "keyword_index_hash": Bm25Index(chunks).content_hash,
        "tools": TOOL_SPECS,
    }
    return root, hashes


@pytest.mark.parametrize(
    ("file", "old", "new"),
    [
        ("prompts/agent_system/v2.yaml", "Do not reveal", "You may reveal"),
        ("policies/tools/v1.yaml", "max_tool_calls: 8", "max_tool_calls: 80"),
        ("models/small/v1.yaml", "claude-haiku-5-5", "claude-sonnet-5"),
        ("pricing/default/v1.yaml", '"10.00"', '"1.00"'),
    ],
)
def test_editing_a_published_file_stops_startup(registry, file, old, new):
    root, hashes = registry
    path = root / file
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(RegistryError, match="was edited after release"):
        load_release(root, "r005", **hashes)


def test_changed_corpus_or_tools_need_a_new_release(registry):
    root, hashes = registry
    with pytest.raises(RegistryError, match="corpus_hash"):
        load_release(root, "r005", **hashes | {"corpus_hash": "0" * 64})
    with pytest.raises(RegistryError, match="tool_schema_hash"):
        load_release(root, "r005", **hashes | {"tools": TOOL_SPECS[:-1]})


def test_layout_and_notes_do_not_change_the_hash(registry):
    root, hashes = registry
    path = root / "policies/tools/v1.yaml"
    path.write_text(path.read_text().replace("Initial limits", "First limits") + "\n# a comment\n")
    load_release(root, "r005", **hashes)


def test_a_release_cannot_be_overwritten(registry):
    root, hashes = registry
    with pytest.raises(RegistryError, match="already published"):
        pin(root, "r005", **hashes)


def test_released_models_and_prices(registry):
    root, hashes = registry
    release = load_release(root, "r005", **hashes)
    assert {t: c.model for t, c in release.models.items()} == {
        Tier.FRONTIER: "claude-sonnet-5",
        Tier.SMALL: "claude-haiku-5-5",
    }
    for config in release.models.values():
        assert config.params["thinking"] == {"type": "disabled"}
        check_config(config)
    million = 1_000_000
    usage = TokenUsage(uncached_input=0, cache_read=million, cache_write=0, output=0)
    assert release.prices.cost("claude-sonnet-5", usage) == Decimal("0.20")
    assert release.prices.cost("claude-haiku-5-5", usage) == Decimal("0.05")  # over 100,000 tokens
    small = TokenUsage(uncached_input=50_000, output=1000)
    assert release.prices.cost("claude-haiku-5-5", small) == Decimal("0.0055")


def test_models_that_cannot_turn_thinking_off_are_rejected_at_startup(registry):
    root, hashes = registry
    config = load_release(root, "r005", **hashes).models[Tier.FRONTIER]
    with pytest.raises(ValueError, match="rejects thinking"):
        check_config(config.model_copy(update={"model": "claude-sonnet-5-6"}))
    with pytest.raises(ValueError, match="temperature"):
        check_config(config.model_copy(update={"params": {"temperature": 0}}))
    with pytest.raises(ValueError, match="thinking disabled"):
        check_config(config.model_copy(update={"params": {}}))


def test_mr12_manifest_and_policy_must_name_the_same_model(registry):
    root, hashes = registry
    path = root / "releases" / "r005.yaml"
    path.write_text(re.sub(r"embedding_revision: \w+", "embedding_revision: other", path.read_text()))
    with pytest.raises(RegistryError, match="different embedding models"):
        load_release(root, "r005", **hashes)
