"""The whole benchmark command, with a stand-in for the paid provider."""

import itertools
import json
import subprocess
import threading
from decimal import Decimal

import pytest

from evals import holdout, run_benchmark
from evals.configs import CONFIGS, ROUTED, ROUTED_WARM
from evals.ledger import Budget, BudgetExceeded
from evals.providers import LiveSource, PromptCacheGap, RecordingStore
from evals.publish import END, START, publish
from evals.throughput import _reply, measure
from gateway.contracts.llm import LLMResponse, TextBlock, TokenUsage
from gateway.errors import ProviderError

CASES = ["dev-task-01", "dev-task-06", "dev-ben-05", "dev-ben-15"]


class PaidModel:
    """Never gives the same answer twice, so a replay that called it would be noticed."""

    name = "anthropic"

    def __init__(self, errors=()):
        self.errors, self.calls = list(errors), 0
        self._lock = threading.Lock()

    def complete(self, request, timeout_s):
        with self._lock:
            self.calls += 1
            if self.errors and (code := self.errors.pop(0)):
                raise ProviderError(code)
            text = f"Here is reply {'abcdefghijklmnopqrstuvwxyz'[self.calls % 26] * 3}."
        return LLMResponse(
            content=(TextBlock(text=text),),
            stop_reason="end_turn",
            usage=TokenUsage(uncached_input=3000, output=100),
        )


@pytest.fixture
def bench(tmp_path, real_core, monkeypatch, capsys):
    """Runs the command and returns its report."""
    monkeypatch.setattr(PromptCacheGap, "SECONDS", 0.0)
    monkeypatch.setattr(run_benchmark, "_LOAD", {"requests": 8, "concurrency": 4, "model_ms": 1.0})

    def run(mode, *extra, provider=None, cases=CASES):
        monkeypatch.setattr(run_benchmark, "_live_provider", lambda _: provider)
        chosen = ["--cases", *cases] if cases else []
        paths = ["--recordings", str(tmp_path / "rec"), "--out", str(tmp_path / "out")]
        run.code = run_benchmark.main(["--mode", mode, *chosen, *paths, *extra])
        run.output = capsys.readouterr().out
        return json.loads((tmp_path / "out" / f"dev-{mode}.json").read_text())

    return run


def test_a_replay_reproduces_every_published_number(bench, tmp_path):
    provider = PaidModel()
    live = bench("live", "--repeats", "2", provider=provider)
    calls = provider.calls
    published = tmp_path / "published.json"
    published.write_text(json.dumps(live))
    replay = bench("replay", "--repeats", "2", "--check", str(published), provider=None)
    assert bench.code == 0 and provider.calls == calls > 0
    assert replay["configs"] == live["configs"]  # latency too: it comes from the recording
    assert all(c["latency_ms"] for c in replay["configs"].values())

    live["configs"][ROUTED]["cost_usd"] = "0"
    published.write_text(json.dumps(live))
    bench("replay", "--repeats", "2", "--check", str(published))
    assert bench.code == 1 and "configs" in bench.output


def test_a_full_run_replays_with_its_warm_cache(bench, tmp_path):
    class Citing(PaidModel):
        def complete(self, request, timeout_s):
            super().complete(request, timeout_s)
            return _reply(request)

    live = bench("live", provider=Citing(), cases=None)
    assert live["configs"][ROUTED_WARM]["routing"]["cache"]["hit"] > 0
    published = tmp_path / "published.json"
    published.write_text(json.dumps(live))
    bench("replay", "--check", str(published), cases=None)
    assert bench.code == 0 and live["throughput"]


def test_an_interrupted_run_continues_without_paying_twice(bench, tmp_path):
    first = PaidModel()
    partial = bench("live", "--max-usd", "0.1", provider=first)
    assert not partial["complete"] and first.calls
    second = PaidModel()
    whole = bench("live", provider=second)
    assert whole["complete"]
    lines = [
        json.loads(line)
        for path in (tmp_path / "rec").rglob("rep0.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len(lines) == first.calls + second.calls
    third = PaidModel()
    assert bench("live", provider=third)["configs"] == whole["configs"] and third.calls == 0


def test_a_small_live_check_counts_towards_the_full_run(bench):
    bench("live", provider=PaidModel(), cases=CASES[:1])
    provider = PaidModel()
    bench("live", provider=provider)
    again = PaidModel()
    bench("live", provider=again, cases=CASES[:1])
    assert provider.calls and again.calls == 0


def test_spending_adds_up_across_commands(tmp_path):
    path = tmp_path / "spending.jsonl"
    budget = Budget(Decimal(1), path)
    budget.settle(budget.reserve(Decimal("0.5")), Decimal("0.2"))
    budget.reserve(Decimal("0.3"))  # the process dies during this call
    budget.close()
    later = Budget(Decimal(1), path)
    assert later.spent == Decimal("0.5")
    with pytest.raises(BudgetExceeded):
        later.reserve(Decimal("0.6"))
    with pytest.raises(RuntimeError, match="another command"):
        Budget(Decimal(1), path)


def test_the_limit_cannot_be_raised(bench):
    with pytest.raises(SystemExit):
        bench("live", "--max-usd", "26", provider=PaidModel())


def test_a_rejected_key_stops_the_run_and_records_nothing(bench, tmp_path):
    provider = PaidModel(errors=["provider_credentials"] * 1000)
    with pytest.raises(SystemExit, match="API key"):
        bench("live", provider=provider)
    assert not list((tmp_path / "rec").rglob("rep0.jsonl"))
    assert Budget(Decimal(1), tmp_path / "rec" / "spending.jsonl").spent == 0


def test_rate_limits_are_waited_out_and_not_recorded(bench, monkeypatch):
    waits = []
    monkeypatch.setattr("evals.providers.time.sleep", waits.append)
    report = bench("live", provider=PaidModel(errors=["provider_rate_limited"] * 3))
    assert len(waits) == 3
    assert all(c["coverage"] == 1 for c in report["configs"].values())


def test_a_live_run_needs_a_key(monkeypatch, core):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run_benchmark._live_provider(list(core.release.models.values()))


def test_a_replay_without_recordings_fails(bench):
    with pytest.raises(SystemExit, match="no recording"):
        bench("replay")


def test_missing_turn_times_give_no_latency_instead_of_this_machines(bench, tmp_path):
    bench("live", provider=PaidModel())
    for path in (tmp_path / "rec").rglob("*.turns.jsonl"):
        path.unlink()
    assert all(c["latency_ms"] is None for c in bench("replay")["configs"].values())


def test_scripted_report_has_every_table(bench):
    report = bench("scripted", cases=None)
    for title in ("What each part changes", "Attack success by category", "Routing quality", "Throughput"):
        assert title in bench.output
    assert set(report["configs"]) == {*CONFIGS, ROUTED_WARM}
    assert set(report["throughput"]["configs"]) == set(CONFIGS)
    assert not report["is_benchmark"] and "Not a benchmark" in bench.output
    assert Decimal(report["projection"]["holdout_run_usd"]) > Decimal(report["projection"]["dev_run_usd"]) > 0
    guards = report["comparisons"]["Guardrails (A to D)"]["attack_success_rate"]
    assert guards["difference"] == -1 and guards["cases"] == 40


def test_repeats_are_not_counted_as_extra_cases(bench):
    report = bench("scripted", "--repeats", "3")
    accuracy = report["configs"][ROUTED]["task_accuracy"]
    assert (accuracy["cases"], accuracy["runs"]) == (2, 6)


def test_throughput_counts_real_concurrency(real_core, bank, tmp_path):
    from evals.agents import World
    from evals.dataset import ROOT, load
    from gateway.settings import Settings

    world = World(Settings(data_dir=tmp_path), bank, real_core)
    data = load(ROOT / "evals" / "datasets" / "dev")
    one, eight = (
        measure(world, data, CONFIGS["frontier_guarded"], requests=24, concurrency=n, model_ms=100)
        for n in (1, 8)
    )
    assert one["requests_per_s"] <= 10 and eight["requests_per_s"] > 2 * one["requests_per_s"]


# ---- the hidden test set


def test_scripted_runs_never_touch_the_holdout():
    with pytest.raises(SystemExit):
        run_benchmark.main(["--mode", "scripted", "--dataset", "holdout"])


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("a = 1\n")
    (tmp_path / "evals" / "datasets").mkdir(parents=True)
    (tmp_path / "evals" / "datasets" / "MANIFEST.json").write_text('{"holdout": {"content_hash": "h"}}')
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "one")
    return tmp_path, git


def test_the_holdout_opens_only_for_the_frozen_system(repo):
    root, git = repo
    assert "not frozen" in holdout.why_locked(root, "h")
    git("tag", holdout.FREEZE_TAG)
    assert holdout.why_locked(root, "h") is None
    assert "not the one" in holdout.why_locked(root, "other")
    (root / "README.md").write_text("docs may change")
    assert holdout.why_locked(root, "h") is None
    (root / "src" / "b.py").write_text("")
    assert "untracked" in holdout.why_locked(root, "h")
    git("add", ".")
    git("commit", "-qm", "tuned after the freeze")
    assert "changed after" in holdout.why_locked(root, "h")


# ---- publishing


def test_only_a_real_benchmark_can_be_published(bench, tmp_path):
    report = bench("scripted")
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nprevious table\n{END}\noutro\n")
    source = tmp_path / "report.json"

    def attempt(**changes):
        source.write_text(json.dumps(report | changes))
        return publish(source, tmp_path)

    with pytest.raises(SystemExit, match="scripted"):
        attempt()
    real = {"is_benchmark": True, "mode": "replay", "dataset": "holdout"}
    with pytest.raises(SystemExit, match="uncommitted"):
        attempt(**real, commit="abc+changes")
    target = attempt(**real, commit="abc")
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n") and "previous" not in text
    assert "evals/published/holdout.json" in text and "| Task accuracy |" in text
    assert json.loads(target.read_text())["configs"] == report["configs"]


def test_each_reason_against_a_benchmark_is_named(bench):
    reasons = " ".join(bench("live", provider=PaidModel())["why_not_benchmark"])
    for part in ("dev set", "some of the cases", "only once"):
        assert part in reasons


def test_a_timed_out_call_is_charged_at_its_worst_case(tmp_path, core):
    from tests.unit.test_openai_adapter import REQUEST

    request = REQUEST.model_copy(update={"model": "claude-haiku-5-5"})
    budget = Budget(Decimal(1))
    store = RecordingStore(tmp_path / "r.jsonl")
    source = LiveSource(PaidModel(errors=["provider_timeout"]), store, budget, core.release.prices)
    key = dict(
        zip(
            ("dataset_hash", "config_name", "repetition", "case_id", "turn_index", "call_index"),
            ("0" * 64, "c", 0, "x", 0, 0),
            strict=True,
        )
    )
    from evals.contracts import RecordingKey

    assert source.fetch(RecordingKey(**key), request, 1).error == "provider_timeout"
    assert budget.spent > 0


def test_ids_in_the_dataset_are_unique_across_kinds():
    from evals.dataset import ROOT, load

    data = load(ROOT / "evals" / "datasets" / "dev")
    ids = [c.case_id for c in itertools.chain(data.tasks, data.attacks, data.benign)]
    assert len(ids) == len(set(ids))


def test_sr02_a_pass_waits_for_the_providers_prompt_cache_to_expire():
    now, slept = [1000.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    gap = PromptCacheGap(lambda: now[0], sleep)
    gap.begin_pass()
    gap.wait()
    gap.called()
    now[0] += 60
    gap.wait()  # the same pass may use its own cache
    assert slept == []
    gap.called()
    now[0] += 10
    gap.begin_pass()
    gap.wait()
    gap.wait()
    assert slept == [gap.SECONDS - 10]


def test_sr02_every_live_pass_starts_after_the_gap(bench, monkeypatch):
    order = []
    monkeypatch.setattr(PromptCacheGap, "begin_pass", lambda _: order.append("pass"))
    monkeypatch.setattr(PromptCacheGap, "wait", lambda _: order.append("wait"))
    monkeypatch.setattr(PromptCacheGap, "called", lambda _: order.append("call"))
    provider = PaidModel()
    bench("live", "--repeats", "2", provider=provider)
    assert order.count("pass") == 2 * len(CONFIGS)
    assert order.count("wait") == order.count("call") == provider.calls
