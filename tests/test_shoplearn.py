"""Tests for shoplearn. Run from the repository root: python -m pytest"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.cli import main, q_sha256
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Trainer

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    """Run python -m shoplearn as a separate program, like the marker does."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *args],
                          capture_output=True, text=True, cwd=ROOT)


# 1. LEARNERS FROM LAB 07

def test_learners_pass_the_lab_checks():
    core.check_bellman_backup(bellman_backup)
    core.check_q_learning(epsilon_greedy, q_update)


# 2. TRAINING MATCHES run_q_learning

@pytest.mark.parametrize("fee, seed, days", [(0, 0, 500), (200, 3, 1000)])
def test_fresh_training_matches_run_q_learning(fee, seed, days):
    params = core.ShopParams(order_fixed_cost=fee)
    ref = core.run_q_learning(params, GAMMA, days, seed, epsilon_greedy, q_update)
    trainer = Trainer(fee, seed)
    trainer.train(days)
    mine = core.greedy_policy(trainer.q, trainer.mask)
    assert np.array_equal(mine.probs, ref.policy.probs)
    assert core.score_policy(params, mine, GAMMA) == ref.score


# 3. THE PART THAT REMEMBERS: A days + resume B days == A + B days

@pytest.mark.parametrize("a, b", [(1, 1), (99, 1), (100, 100), (150, 333), (777, 23)])
def test_resume_gives_same_table_bit_for_bit(tmp_path, a, b):
    one_go = Trainer(200, 7)
    one_go.train(a + b)

    first = Trainer(200, 7)
    first.train(a)
    checkpoint.save(first, tmp_path / "ck.json")
    second = checkpoint.load(tmp_path / "ck.json")
    second.train(b)

    assert q_sha256(second.q) == q_sha256(one_go.q)
    assert np.array_equal(second.visits, one_go.visits)
    assert second.days_trained == a + b


def test_resume_with_non_default_settings(tmp_path):
    one_go = Trainer(50, 4, alpha=0.3, half_life=float("inf"), epsilon=0.1)
    one_go.train(400)
    first = Trainer(50, 4, alpha=0.3, half_life=float("inf"), epsilon=0.1)
    first.train(250)
    checkpoint.save(first, tmp_path / "ck.json")
    second = checkpoint.load(tmp_path / "ck.json")
    second.train(150)
    assert q_sha256(second.q) == q_sha256(one_go.q)


def test_cli_resume_into_same_file(tmp_path):
    ck = str(tmp_path / "ck.json")
    full = str(tmp_path / "full.json")
    assert main(["train", "--fee", "200", "--days", "300", "--seed", "1", "--out", ck]) == 0
    assert main(["train", "--fee", "200", "--days", "200", "--seed", "1",
                 "--resume", ck, "--out", ck]) == 0
    assert main(["train", "--fee", "200", "--days", "500", "--seed", "1", "--out", full]) == 0
    assert q_sha256(checkpoint.load(ck).q) == q_sha256(checkpoint.load(full).q)


def test_same_command_same_file(tmp_path):
    for name in ("x.json", "y.json"):
        main(["train", "--fee", "100", "--days", "300", "--seed", "5",
              "--out", str(tmp_path / name)])
    assert (tmp_path / "x.json").read_bytes() == (tmp_path / "y.json").read_bytes()


# 4. EVALUATE AND COMPARE PRINT ONE JSON OBJECT

def test_evaluate_output(tmp_path):
    ck = str(tmp_path / "ck.json")
    run_cli("train", "--fee", "200", "--days", "300", "--seed", "0", "--out", ck)
    result = run_cli("evaluate", ck)
    assert result.returncode == 0
    out = json.loads(result.stdout)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret",
                "policy", "q_sha256"):
        assert key in out
    assert out["days_trained"] == 300
    assert len(out["policy"]) == 11
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])
    assert out["regret"] >= -1e-6


def test_compare_output():
    result = run_cli("compare", "--fee", "200", "--days", "300", "--n-seeds", "2")
    assert result.returncode == 0
    out = json.loads(result.stdout)
    names = [r["route"] for r in out["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in out["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= set(route)


# 5. ERRORS: non-zero exit, message on stderr, no traceback, no --out written

def assert_clean_failure(result, out_path=None):
    assert result.returncode != 0
    assert result.stderr.strip() != ""
    assert "Traceback" not in result.stderr
    if out_path is not None:
        assert not out_path.exists()


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.json"
    result = run_cli("train", "--fee", "0", "--days", "5", "--seed", "0",
                     "--resume", str(tmp_path / "nope.json"), "--out", str(out))
    assert_clean_failure(result, out)
    assert_clean_failure(run_cli("evaluate", str(tmp_path / "nope.json")))


def make_checkpoint(tmp_path):
    ck = tmp_path / "ck.json"
    run_cli("train", "--fee", "200", "--days", "50", "--seed", "1", "--out", str(ck))
    return ck


def test_truncated_checkpoint(tmp_path):
    ck = make_checkpoint(tmp_path)
    ck.write_bytes(ck.read_bytes()[:200])
    assert_clean_failure(run_cli("evaluate", str(ck)))


def test_changed_number_in_checkpoint(tmp_path):
    ck = make_checkpoint(tmp_path)
    data = json.loads(ck.read_text())
    data["body"]["days_trained"] = 999
    ck.write_text(json.dumps(data))
    assert_clean_failure(run_cli("evaluate", str(ck)))


def test_unknown_format_version(tmp_path):
    ck = make_checkpoint(tmp_path)
    data = json.loads(ck.read_text())
    data["body"]["format_version"] = 99
    ck.write_text(json.dumps(data))
    result = run_cli("evaluate", str(ck))
    assert_clean_failure(result)
    assert "version" in result.stderr


def test_not_json_at_all(tmp_path):
    ck = tmp_path / "ck.json"
    ck.write_text("hello")
    assert_clean_failure(run_cli("evaluate", str(ck)))


@pytest.mark.parametrize("flag, value", [("--seed", "2"), ("--fee", "100"),
                                         ("--alpha", "0.4"), ("--half-life", "inf"),
                                         ("--epsilon", "0.3")])
def test_resume_mismatch(tmp_path, flag, value):
    ck = make_checkpoint(tmp_path)
    out = tmp_path / "new.json"
    args = {"--fee": "200", "--seed": "1"}
    extra = []
    if flag in args:
        args[flag] = value
    else:
        extra = [flag, value]
    result = run_cli("train", "--fee", args["--fee"], "--days", "5", "--seed", args["--seed"],
                     "--resume", str(ck), "--out", str(out), *extra)
    assert_clean_failure(result, out)


def test_mismatch_does_not_touch_checkpoint(tmp_path):
    ck = make_checkpoint(tmp_path)
    before = ck.read_bytes()
    result = run_cli("train", "--fee", "200", "--days", "5", "--seed", "9",
                     "--resume", str(ck), "--out", str(ck))
    assert_clean_failure(result)
    assert ck.read_bytes() == before


@pytest.mark.parametrize("args", [
    ["train", "--days", "5", "--seed", "0", "--out", "x.json"],            # no --fee
    ["train", "--fee", "-1", "--days", "5", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "5", "--seed", "-3", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--alpha", "1.5"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--half-life", "0"],
    ["train", "--fee", "0", "--days", "5", "--seed", "0", "--out", "x.json", "--epsilon", "2"],
    ["train", "--fee", "abc", "--days", "5", "--seed", "0", "--out", "x.json"],
    ["compare", "--fee", "0", "--days", "100", "--n-seeds", "1"],
])
def test_bad_arguments(tmp_path, args):
    args = [str(tmp_path / a) if a == "x.json" else a for a in args]
    result = run_cli(*args)
    assert_clean_failure(result, tmp_path / "x.json")