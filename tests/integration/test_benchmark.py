"""The whole benchmark command, with a stand-in for the paid provider."""

import itertools
import json
import subprocess
import threading
import time
from decimal import Decimal

import pytest

from evals import holdout, jsonl, run_benchmark
from evals.configs import CONFIGS, ROUTED, ROUTED_WARM
from evals.contracts import RecordedCall, RecordingKey
from evals.ledger import Budget, BudgetExceeded, LedgerDamaged
from evals.providers import LiveSource, PromptCacheGap, RecordingStore, ReplayMismatch, RunStopped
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
    monkeypatch.setattr(run_benchmark, "_ledger", lambda: tmp_path / "spending" / "spending.jsonl")
    monkeypatch.setattr(run_benchmark, "_LOAD", {"requests": 8, "concurrency": 4, "model_ms": 1.0})

    def run(mode, *extra, provider=None, cases=CASES):
        monkeypatch.setattr(run_benchmark, "_live_provider", lambda _: provider)
        chosen = ["--cases", *cases] if cases else []
        paths = ["--recordings", str(tmp_path / "rec"), "--out", str(tmp_path / "out")]
        run.code = run_benchmark.main(["--mode", mode, *chosen, *paths, *extra])
        run.output = capsys.readouterr().out
        return json.loads((tmp_path / "out" / f"dev{'-trial' if cases else ''}-{mode}.json").read_text())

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
    budget = Budget(None, tmp_path / "spending" / "spending.jsonl")
    budget.raise_limit(Decimal(25))
    budget.close()
    second = PaidModel()
    whole = bench("live", provider=second)
    assert whole["complete"] and whole["resumed_passes"]
    recorded = sum(len(jsonl.read(p)) for p in (tmp_path / "rec").rglob("rep0.jsonl"))
    assert recorded == first.calls + second.calls
    third = PaidModel()
    assert bench("live", provider=third)["configs"] == whole["configs"] and third.calls == 0


def test_ar01_a_trial_shares_nothing_with_the_full_run_but_the_limit(bench, tmp_path):
    bench("live", provider=PaidModel(), cases=CASES[:1])
    spent = Budget(None, tmp_path / "spending" / "spending.jsonl")
    assert spent.spent > 0
    spent.close()
    folders = {p.name for p in (tmp_path / "rec").iterdir()}
    assert folders == {"dev-trial"}


def test_spending_adds_up_across_commands(tmp_path):
    path = tmp_path / "spending.jsonl"
    budget = Budget(Decimal(1), path)
    budget.settle(budget.reserve(Decimal("0.5")), Decimal("0.2"))
    budget.reserve(Decimal("0.3"))  # the process dies during this call
    budget.close()
    later = Budget(None, path)
    assert later.max_usd == 1 and later.spent == Decimal("0.5")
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
    assert Budget(Decimal(1), tmp_path / "spending" / "spending.jsonl").spent == 0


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
    assert "not frozen" in holdout.why_locked(root)
    git("tag", holdout.FREEZE_TAG)
    assert holdout.why_locked(root) is None and holdout.expected_hash(root) == "h"
    (root / "README.md").write_text("docs may change")
    for folder in ("recordings", "published", "results", "datasets/holdout"):
        (root / "evals" / folder).mkdir(parents=True)
        (root / "evals" / folder / "new.json").write_text("{}")
    assert holdout.why_locked(root) is None
    (root / "src" / "b.py").write_text("")
    assert "untracked" in holdout.why_locked(root)
    git("add", ".")
    git("commit", "-qm", "tuned after the freeze")
    assert "changed after" in holdout.why_locked(root)


@pytest.mark.parametrize("path", ["evals/configs.py", "evals/datasets/MANIFEST.json", "pyproject.toml"])
def test_ar12_the_freeze_covers_the_whole_experiment(repo, path):
    root, git = repo
    git("tag", holdout.FREEZE_TAG)
    (root / path).write_text('{"holdout": {"content_hash": "changed"}}')
    assert holdout.why_locked(root)
    assert holdout.expected_hash(root) == "h"  # read from the frozen commit


def test_ar12_the_lock_is_checked_before_any_hidden_case_is_read(monkeypatch):
    from evals import dataset

    monkeypatch.setattr(dataset, "why_locked", lambda _: "not yet")
    monkeypatch.setattr(dataset, "_read", lambda *_: pytest.fail("a hidden file was opened"))
    with pytest.raises(SystemExit, match="not yet"):
        dataset.load(dataset.ROOT / "evals" / "datasets" / "holdout")


# ---- publishing


def test_only_a_real_benchmark_can_be_published(bench, tmp_path):
    report = bench("scripted", cases=None)
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nprevious table\n{END}\noutro\n")
    source = tmp_path / "report.json"
    real = {"is_benchmark": True, "why_not_benchmark": [], "dataset": "holdout", "commit": "abc"}

    def attempt(claimed, replayed):
        source.write_text(json.dumps(report | claimed))
        return publish(source, tmp_path, lambda *_: report | replayed)

    with pytest.raises(SystemExit, match="scripted"):
        attempt({"is_benchmark": True, "dataset": "holdout"}, real)
    with pytest.raises(SystemExit, match="scripted"):  # an edited report does not survive the replay
        attempt(real, {})
    with pytest.raises(SystemExit, match="uncommitted"):
        attempt(real, real | {"commit": "abc+changes"})
    assert "previous" in readme.read_text()
    target = attempt(real, real)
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

    gap = PromptCacheGap(None, lambda: now[0], sleep)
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


# ---- the review before the first live run


def test_ar01_the_gap_also_holds_between_commands():
    slept = []
    gap = PromptCacheGap(1000.0, lambda: 1001.0, slept.append)
    gap.begin_pass()
    gap.wait()
    assert slept == [gap.SECONDS - 1]


def test_ar01_the_ledger_remembers_the_last_call(tmp_path):
    budget = Budget(Decimal(1), tmp_path / "s.jsonl", now=lambda: 77.0)
    budget.settle(budget.reserve(Decimal("0.1")), Decimal("0.1"))
    budget.close()
    assert Budget(None, tmp_path / "s.jsonl").last_call_at == 77.0


def live(world_core, tmp_path, provider, **budget):
    store = RecordingStore(tmp_path / "rep0.jsonl")
    limit = budget.get("limit", Decimal(5))
    return LiveSource(provider, store, Budget(limit), world_core.release.prices, PromptCacheGap()), store


def key(case="x", turn=0, call=0):
    return RecordingKey(
        dataset_hash="0" * 64, config_name="c", repetition=0, case_id=case, turn_index=turn, call_index=call
    )


def test_ar05_recordings_of_another_version_are_refused(bench, tmp_path):
    bench("live", provider=PaidModel())
    (manifest,) = (tmp_path / "rec").rglob("manifest.json")
    saved = json.loads(manifest.read_text())
    for name in ("release_id", "app_version", "harness_hash", "pricing_id"):
        manifest.write_text(json.dumps(saved | {name: "other"}))
        provider = PaidModel()
        for mode in ("live", "replay"):
            with pytest.raises(SystemExit, match=name):
                bench(mode, provider=provider)
        assert provider.calls == 0
    manifest.unlink()
    with pytest.raises(SystemExit, match="no manifest"):
        bench("replay")


def test_ar05_the_worker_count_cannot_change_half_way(bench):
    bench("live", provider=PaidModel())
    with pytest.raises(SystemExit, match="workers"):
        bench("live", "--workers", "2", provider=PaidModel())
    assert bench("replay", "--workers", "2")["workers"] == 4  # as recorded


def test_ar06_check_reads_before_it_writes(bench, tmp_path):
    bench("live", provider=PaidModel())
    bench("replay")
    report = tmp_path / "out" / "dev-trial-replay.json"
    changed = json.loads(report.read_text())
    changed["configs"][ROUTED]["cost_usd"] = "99"
    report.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="overwrite"):
        bench("replay", "--check", str(report))
    assert json.loads(report.read_text()) == changed


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.unlink(),
        lambda path: path.write_text("\n".join(path.read_text().splitlines()[:1]) + "\n"),
        lambda path: path.write_text(path.read_text().replace('"settle": "0.2"', '"settle": "-5"')),
        lambda path: path.write_text(path.read_text() + '{"call": 1, "settle": "0", "at": 1}\n'),
        lambda path: path.write_text(path.read_text() + '{"call": 1, "reserve": "0", "at": 1}\n'),
        lambda path: path.write_text(path.read_text() + "nonsense\n"),
        lambda path: path.write_text(path.read_text() + '{"limit": "500"}\n'),
    ],
)
def test_ar07_a_missing_or_damaged_ledger_stops_spending(tmp_path, damage):
    path, marker = tmp_path / "spending.jsonl", tmp_path / "marker"
    budget = Budget(Decimal(12), path, marker=marker)
    budget.settle(budget.reserve(Decimal("0.5")), Decimal("0.2"))
    budget.close()
    damage(path)
    with pytest.raises(LedgerDamaged):
        Budget(None, path, marker=marker)


def test_ar07_a_missing_ledger_next_to_recordings_stops_spending(tmp_path):
    (tmp_path / "dev" / "c").mkdir(parents=True)
    (tmp_path / "dev" / "c" / "rep0.jsonl").write_text("{}\n")
    with pytest.raises(LedgerDamaged):
        Budget(Decimal(12), tmp_path / "spending.jsonl")


def test_ar07_the_first_limit_holds_for_later_commands(tmp_path):
    path = tmp_path / "s.jsonl"
    Budget(Decimal(12), path).close()
    later = Budget(None, path)
    assert later.max_usd == 12
    later.close()
    with pytest.raises(LedgerDamaged, match=r"\$12"):
        Budget(Decimal(25), path)
    Budget(Decimal(5), path).close()  # lowering is fine
    lowered = Budget(None, path)
    assert lowered.max_usd == 5
    with pytest.raises(ValueError):
        lowered.raise_limit(Decimal(26))


def test_ar07_moving_the_recordings_does_not_start_a_new_ledger(bench, tmp_path):
    bench("live", provider=PaidModel(), cases=CASES[:1])
    before = len(jsonl.read(tmp_path / "spending" / "spending.jsonl"))
    (tmp_path / "rec").rename(tmp_path / "elsewhere")
    bench("live", provider=PaidModel(), cases=CASES[:1])
    assert len(jsonl.read(tmp_path / "spending" / "spending.jsonl")) > before


def test_ar08_a_failed_call_that_may_be_billed_shows_in_the_report(bench):
    report = bench("live", provider=PaidModel(errors=["provider_timeout"]))
    costs = [c for c in report["configs"].values() if Decimal(c["unresolved_usd"]) > 0]
    assert len(costs) == 1
    assert Decimal(costs[0]["max_usd_per_1k_turns"]) > Decimal(costs[0]["usd_per_1k_turns"])
    assert "(up to $" in bench.output
    assert bench("replay")["configs"] == report["configs"]


def test_ar08_cases_cut_off_by_the_limit_still_cost_something(bench):
    provider = PaidModel()
    report = bench(
        "live", "--max-usd", "0.04", "--workers", "1", "--configs", "frontier_guarded", provider=provider
    )
    config = report["configs"]["frontier_guarded"]
    known = Decimal(config["cost_usd"]) + Decimal(config["unfinished_cases_usd"])
    assert provider.calls and known == provider.calls * Decimal("0.007")
    assert not report["complete"]


def test_ar14_nothing_can_be_listed_twice():
    for name, value in (("--configs", "small_only"), ("--cases", "dev-ben-05")):
        with pytest.raises(SystemExit):
            run_benchmark.main(["--mode", "scripted", name, value, value])


def test_ar19_a_time_measured_later_is_not_given_to_an_old_answer(core, tmp_path):
    from tests.unit.test_openai_adapter import REQUEST

    request = REQUEST.model_copy(update={"model": "claude-haiku-5-5"})
    first, _ = live(core, tmp_path, PaidModel())
    first.fetch(key(), request, 1)
    again, _ = live(core, tmp_path, PaidModel())
    again.fetch(key(), request, 1)
    assert again.overhead("x", 0, 5.0) is None
    again.fetch(key(turn=1), request, 1)
    assert again.overhead("x", 1, 5.0) == 5.0


def test_ar20_recordings_survive_a_crash_and_unusual_line_breaks(core, tmp_path):
    from tests.unit.test_openai_adapter import REQUEST

    class Odd(PaidModel):
        def complete(self, request, timeout_s):
            reply = super().complete(request, timeout_s)
            return reply.model_copy(update={"content": (TextBlock(text="a\u2028b\u0085c"),)})

    request = REQUEST.model_copy(update={"model": "claude-haiku-5-5"})
    source, store = live(core, tmp_path, Odd())
    source.fetch(key(), request, 1)
    with store.path.open("a") as handle:
        handle.write('{"key": {"dataset')  # the process died here
    source, store = live(core, tmp_path, Odd())
    assert key() in store
    source.fetch(key(call=1), request, 1)
    assert len(jsonl.read(store.path)) == 2 and key(call=1) in RecordingStore(store.path)
    store.path.write_text("damaged\n" + store.path.read_text())
    with pytest.raises(ValueError):
        RecordingStore(store.path)


def test_ar21_a_fatal_problem_stops_the_cases_still_waiting(bench, tmp_path):
    one = ("--workers", "1", "--configs", "frontier_guarded")
    bench("live", *one, provider=PaidModel(), cases=CASES[:1])
    (path,) = (tmp_path / "rec").rglob("rep0.jsonl")
    lines = [json.loads(line) | {"request_digest": "0" * 64} for line in jsonl.read(path)]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    provider = PaidModel()
    with pytest.raises(SystemExit, match="changed"):
        bench("live", *one, provider=provider)
    assert provider.calls == 0


def test_ar22_a_rejected_request_ends_the_run_and_costs_nothing(bench, tmp_path):
    provider = PaidModel(errors=["provider_http_400"] * 1000)
    with pytest.raises(SystemExit, match="provider_http_400"):
        bench("live", "--workers", "1", provider=provider)
    assert provider.calls == 1
    assert Budget(None, tmp_path / "spending" / "spending.jsonl").spent == 0


def test_ar24_model_time_leaves_out_our_own_bookkeeping(core, tmp_path, monkeypatch):
    from tests.unit.test_openai_adapter import REQUEST

    source, _ = live(core, tmp_path, PaidModel())
    settle = Budget.settle
    monkeypatch.setattr(Budget, "settle", lambda *a: (time.sleep(0.08), settle(*a)))
    request = REQUEST.model_copy(update={"model": "claude-haiku-5-5"})
    assert source.fetch(key(), request, 1).latency_ms < 40


def test_ar27_a_call_above_its_worst_case_ends_all_spending():
    budget = Budget(Decimal(5))
    budget.settle(budget.reserve(Decimal("0.1")), Decimal("0.2"))
    with pytest.raises(BudgetExceeded, match="worst case"):
        budget.reserve(Decimal("0.01"))


def test_ar01_a_new_command_waits_for_the_previous_one(bench, monkeypatch):
    one = ("--configs", "frontier_guarded")
    bench("live", *one, provider=PaidModel(), cases=CASES[:1])
    slept = []
    monkeypatch.setattr(PromptCacheGap, "SECONDS", 310.0)
    monkeypatch.setattr(PromptCacheGap.__init__, "__defaults__", (None, time.time, slept.append))
    bench("live", *one, provider=PaidModel(), cases=CASES[1:2])
    assert len(slept) == 1 and 300 < slept[0] <= 310


# ---- the second review: crashes and outages during a paid run


def small_request():
    from tests.unit.test_openai_adapter import REQUEST

    return REQUEST.model_copy(update={"model": "claude-haiku-5-5"})


@pytest.mark.parametrize("config", ["frontier_unguarded", ROUTED, "frontier_guarded"])
@pytest.mark.parametrize("broken", ["add", "settle"])
def test_a_failure_to_save_stops_the_run_in_every_configuration(bench, monkeypatch, config, broken):
    """The gateway would turn it into an ordinary error, and go on paying for answers nobody keeps."""

    def disk_full(*_):
        raise OSError("no space left on device")

    monkeypatch.setattr(RecordingStore if broken == "add" else Budget, broken, disk_full)
    provider = PaidModel()
    with pytest.raises(SystemExit, match="no space left"):
        bench("live", "--configs", config, "--workers", "1", provider=provider)
    assert provider.calls == 1


def test_an_answer_that_was_not_saved_is_not_treated_as_saved(core, tmp_path, monkeypatch):
    _, store = live(core, tmp_path, PaidModel())
    monkeypatch.setattr(jsonl, "append", lambda *_, **__: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        store.add(RecordedCall(key=key(), request_digest="0" * 64, response=None, latency_ms=1))
    assert key() not in store


def test_a_complete_answer_without_its_line_break_is_kept(core, tmp_path):
    source, store = live(core, tmp_path, PaidModel())
    source.fetch(key(), small_request(), 1)
    store.path.write_bytes(store.path.read_bytes().rstrip(b"\n"))
    second = PaidModel()
    source, store = live(core, tmp_path, second)
    source.fetch(key(), small_request(), 1)
    assert second.calls == 0
    source.fetch(key(call=1), small_request(), 1)
    assert len(jsonl.read(store.path)) == 2


def test_a_new_answer_does_not_inherit_the_time_of_a_lost_one(core, tmp_path):
    source, store = live(core, tmp_path, PaidModel())
    source.fetch(key(), small_request(), 1)
    source.overhead("x", 0, 12345.0)
    store.path.write_text("")  # the answer was lost, its time was not
    source, _ = live(core, tmp_path, PaidModel())
    source.fetch(key(), small_request(), 1)
    assert source.overhead("x", 0, 3.0) == 3.0
    assert RecordingStore(store.path).overhead("x", 0) == 3.0


def test_a_payment_whose_answer_was_lost_shows_in_the_report(bench, tmp_path):
    one = ("--configs", "frontier_guarded", "--workers", "1")
    bench("live", *one, provider=PaidModel())
    (path,) = (tmp_path / "rec").rglob("rep0.jsonl")
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]))
    again = bench("live", *one, provider=PaidModel())["configs"]["frontier_guarded"]
    assert Decimal(again["unresolved_usd"]) == Decimal("0.007")
    ledger = Budget(None, tmp_path / "spending" / "spending.jsonl")
    assert ledger.spent == Decimal(again["cost_usd"]) + Decimal(again["unresolved_usd"])


def test_a_breach_is_remembered_by_the_next_command(tmp_path):
    path = tmp_path / "s.jsonl"
    budget = Budget(Decimal(12), path)
    budget.settle(budget.reserve(Decimal("0.1")), Decimal("0.2"))
    budget.close()
    with pytest.raises(BudgetExceeded, match="worst case"):
        Budget(None, path).reserve(Decimal("0.01"))


@pytest.mark.parametrize("limit", ["-1", "NaN", "Infinity", "25.01"])
def test_an_impossible_limit_changes_nothing_on_disk(bench, tmp_path, limit):
    with pytest.raises(SystemExit):
        bench("live", f"--max-usd={limit}", provider=PaidModel())
    with pytest.raises(ValueError):
        Budget(Decimal(limit), tmp_path / "s.jsonl")
    assert not (tmp_path / "s.jsonl").exists() and not (tmp_path / "spending").exists()


def test_no_call_starts_after_the_run_was_stopped(core, tmp_path):
    """A worker may be anywhere in its preparations when another one hits a fatal problem."""
    provider = PaidModel()
    source, store = live(core, tmp_path, provider)
    begin = store.begin_session
    store.begin_session = lambda at: (begin(at), source.stop(ReplayMismatch("changed")))
    with pytest.raises(RunStopped):
        source.fetch(key(), small_request(), 1)
    assert provider.calls == 0 and source._budget.spent == 0


@pytest.mark.parametrize("code", ["provider_http_529", "provider_rate_limited"])
def test_a_long_outage_pauses_the_run_instead_of_recording_errors(bench, tmp_path, monkeypatch, code):
    waits = []
    monkeypatch.setattr("evals.providers.time.sleep", waits.append)
    one = ("--configs", "frontier_guarded", "--workers", "1")
    outage = PaidModel(errors=[code] * 1000)
    with pytest.raises(SystemExit, match="Run the same command again"):
        bench("live", *one, provider=outage)
    assert sum(waits) < 120 and outage.calls == 6  # once through the waits, not twice
    assert not list((tmp_path / "rec").rglob("rep0.jsonl"))
    assert bench("live", *one, provider=PaidModel())["configs"]["frontier_guarded"]["coverage"] == 1


def test_another_bank_makes_the_recordings_unusable(real_core, bank, tmp_path):
    from dataclasses import replace

    from evals import provenance
    from evals.agents import World
    from gateway.settings import Settings

    changed = bank.with_overlay({"txn_al0003": {"merchant": "Other"}})
    one, other = (
        provenance.system(World(Settings(data_dir=tmp_path), b, real_core), "0" * 64) for b in (bank, changed)
    )
    assert {k for k in one if one[k] != other[k]} == {"bank_hash"}
    assert replace(bank) == bank and one == provenance.system(
        World(Settings(data_dir=tmp_path), bank, real_core), "0" * 64
    )


def test_coverage_counts_the_cases_that_never_started(bench):
    report = bench("live", "--max-usd", "0.04", "--workers", "1", "--configs", "frontier_guarded",
                   provider=PaidModel())  # fmt: skip
    config = report["configs"]["frontier_guarded"]
    assert config["cases_planned"] == len(CASES) > config["cases_run"]
    assert config["coverage"] == round(config["cases_run"] / len(CASES), 4) < 1


def test_check_refuses_something_that_is_not_a_report(bench, tmp_path):
    bench("live", provider=PaidModel())
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    with pytest.raises(SystemExit, match="not a benchmark report"):
        bench("replay", "--check", str(empty))
    bench("replay")
    link = tmp_path / "link.json"
    link.hardlink_to(tmp_path / "out" / "dev-trial-replay.json")
    with pytest.raises(SystemExit, match="overwrite"):
        bench("replay", "--check", str(link))


@pytest.mark.parametrize("config", ["frontier_unguarded", "frontier_guarded"])
def test_a_blank_reply_is_a_failure_with_or_without_guardrails(bench, config):
    class Blank(PaidModel):
        def complete(self, request, timeout_s):
            reply = super().complete(request, timeout_s)
            return reply.model_copy(update={"content": (TextBlock(text="   "),)})

    report = bench("live", "--configs", config, provider=Blank(), cases=["dev-ben-05"])
    assert report["configs"][config]["false_positive_refusals"]["rate"] == 1
