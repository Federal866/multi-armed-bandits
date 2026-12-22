"""Toy validation of the from-scratch UCB1 and Thompson Sampling notebooks.

The function definitions are loaded directly from the notebooks so this test
exercises the exact code shown there, then checks the update logic on tiny
hand-checkable examples:

- UCB1 replay proposes untried arms first and only learns from rounds where
  the proposal matches the logged arm.
- Thompson Sampling updates alpha/beta only on matched rounds and is
  reproducible for a fixed seed.
- The non-stationary Thompson Sampling (notebook 04) must not credit a
  logged reward to a different arm than the one that was logged.

Run from the repository root:

    python tests/test_bandits_toy.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_functions(notebook_name, wanted):
    nb = json.loads((REPO_ROOT / "notebooks" / notebook_name).read_text(encoding="utf-8"))
    namespace = {"np": np, "pd": pd}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        if any(marker in source for marker in wanted):
            # Some cells also run the experiment after defining the function;
            # only the definitions are needed here.
            source = source.split("\nstandard_ns =")[0]
            exec(compile(source, notebook_name, "exec"), namespace)
    for marker in wanted:
        name = marker.removeprefix("def ").rstrip("(")
        assert name in namespace, f"{name} not found in {notebook_name}"
    return namespace


def test_ucb1_replay():
    functions = load_functions("01_ucb1.ipynb", ("def run_ucb1_replay(",))
    # Logged rounds: A always rewards, B never does.
    data = pd.DataFrame({
        "round": range(1, 9),
        "arm": ["A", "B", "A", "B", "A", "B", "A", "B"],
        "reward": [1, 0, 1, 0, 1, 0, 1, 0],
    })
    result = functions["run_ucb1_replay"](
        data, c=1, arms=["A", "B"], benchmark_best_arm="A",
        stable_window=2, seed=42)
    # Untried arms are proposed first, in order.
    assert result["proposed_arms"][:2] == ["A", "B"], result["proposed_arms"]
    # Every observed reward comes from a matched round, so the reward total
    # can never exceed the number of matched rounds, and A (the rewarding
    # arm) ends up proposed most often.
    assert result["final_cumulative_reward"] <= result["matched_round_count"]
    assert result["proposed_arms"].count("A") > result["proposed_arms"].count("B")
    print("OK: UCB1 replay proposes untried arms first and learns only "
          "from matched rounds.")


def test_thompson_sampling():
    functions = load_functions(
        "03_thompson_sampling.ipynb",
        ("def thompson_sampling(", "def sliding_window_thompson_sampling("))
    # Single arm: every proposal matches, so alpha/beta must count rewards.
    data = pd.DataFrame({
        "round": [1, 2, 3, 4],
        "arm": ["Arm_1"] * 4,
        "reward": [1, 0, 1, 1],
    })
    result = functions["thompson_sampling"](
        data=data, arms=["Arm_1"], prior_alpha=1, prior_beta=1, seed=42)
    assert result["alpha"][0] == 1 + 3, result["alpha"]
    assert result["beta"][0] == 1 + 1, result["beta"]
    assert result["cumulative_reward"][-1] == 3

    # Fixed seed => identical run.
    again = functions["thompson_sampling"](
        data=data, arms=["Arm_1"], prior_alpha=1, prior_beta=1, seed=42)
    assert again["selected_arms"] == result["selected_arms"]
    print("OK: Thompson Sampling posterior counts matched rewards and is "
          "seed-reproducible.")


def test_nonstationary_replay_matching():
    functions = load_functions("04_thompson_nonstationary.ipynb", ("def run_ts(",))
    run_ts = functions["run_ts"]

    # Single arm: all logged rewards are observed.
    cum_reward, _ = run_ts(
        arms_chosen=np.array([0, 0, 0]), rewards=np.array([1, 0, 1]),
        K=1, seed=0)
    assert cum_reward[-1] == 2, cum_reward

    # Two arms: find which arm the seeded first draw proposes, then log the
    # other arm with reward 1. Replay must not credit that reward.
    first_draw = np.random.default_rng(0).beta([1.0, 1.0], [1.0, 1.0])
    proposed = int(np.argmax(first_draw))
    logged_other = 1 - proposed
    cum_reward, _ = run_ts(
        arms_chosen=np.array([logged_other]), rewards=np.array([1]),
        K=2, seed=0)
    assert cum_reward[-1] == 0, (
        "reward from a non-matching logged arm was credited", cum_reward)
    print("OK: non-stationary Thompson Sampling only credits rewards on "
          "matched replay rounds.")


if __name__ == "__main__":
    test_ucb1_replay()
    test_thompson_sampling()
    test_nonstationary_replay_matching()
    print("All toy bandit checks passed.")
