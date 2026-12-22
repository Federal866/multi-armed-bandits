# Multi-Armed Bandits from Scratch

UCB1 and Bernoulli Thompson Sampling implemented **from scratch** — no bandit
library — in four Jupyter notebooks, evaluated by chronological replay on
logged interaction data. The project compares exploration coefficients,
Beta priors, and three ways of handling non-stationarity (standard,
sliding-window and discounted Thompson Sampling).

The practical question behind the notebooks: *given only a log of past
decisions and their rewards, how well would a bandit policy have learned
which option (ad/arm) to show, and how much exploration does it need?*

## Notebooks

| Notebook | What it does |
|---|---|
| [`notebooks/01_ucb1.ipynb`](notebooks/01_ucb1.ipynb) | UCB1 from scratch with chronological replay evaluation; compares exploration coefficients `c = 0.5, 1, 2` on 12,000 logged ad rounds (8 arms) |
| [`notebooks/02_ucb_context.ipynb`](notebooks/02_ucb_context.ipynb) | The same UCB1 comparison on 15,000 rounds that also carry `device`/`region` context columns (context is described but, as with standard UCB1, not used for arm selection) |
| [`notebooks/03_thompson_sampling.ipynb`](notebooks/03_thompson_sampling.ipynb) | Bernoulli Thompson Sampling with Beta posteriors on 18,000 rounds (10 arms); compares three priors, then standard vs. sliding-window Thompson Sampling |
| [`notebooks/04_thompson_nonstationary.ipynb`](notebooks/04_thompson_nonstationary.ipynb) | Thompson Sampling on 20,000 rounds in 4 phases where the best arm changes; compares priors and standard vs. sliding-window vs. discounted updates |

## Datasets

| File | Shape | Contents |
|---|---|---|
| `data/01_UCB_12000_rounds.csv` | 12,000 × 3 | `round`, `arm` (`Ad_A`…`Ad_H`), binary `reward`; overall reward rate 0.108 |
| `data/02_UCB_Context_15000.csv` | 15,000 × 5 | `round`, `device`, `region`, `arm` (`Ad_A`…`Ad_H`), binary `reward`; overall reward rate 0.109 |
| `data/03_Thompson_18000_observations.csv` | 18,000 × 3 | `round`, `arm` (`Arm_1`…`Arm_10`), binary `reward`; overall reward rate 0.117 |
| `data/04_Thompson_NonStationary_20000.csv` | 20,000 × 4 | `round`, `phase` (1–4, 5,000 rounds each), `arm` (`Arm_1`…`Arm_10`), binary `reward`; overall reward rate 0.124 |

> **Dataset source/licence:** these files were provided with the project and
> their original source and licence still need to be confirmed before the
> data is redistributed publicly. If the licence does not allow
> redistribution, replace `data/` with a download link and keep the same
> filenames.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## Methods

All four notebooks use **chronological replay evaluation**: rounds are
processed in logged order, the policy proposes an arm, and the logged reward
is used to update the policy **only when the proposal matches the arm in the
log**. Rewards for arms that were not logged are unknown, so no rewards are
invented and no future information is used. The cost is that only a subset
of rounds (roughly 9–13%) provide feedback.

- **UCB1 (notebooks 01–02):** each arm is scored by
  `mean observed reward + c · sqrt(ln(t) / N_arm)`; arms with no observed
  reward yet are proposed first. Notebook 01 breaks score ties with a seeded
  RNG (`seed=42`). Three exploration coefficients (`c = 0.5, 1, 2`) are
  compared on matched rounds, cumulative reward on matches, a regret proxy
  and time to identify the historically best arm.
- **Thompson Sampling (notebooks 03–04):** every arm keeps a Beta(α, β)
  posterior over its reward probability. Each round samples once from every
  posterior, proposes the arm with the largest sample, and on a matched round
  increments α (reward 1) or β (reward 0). Priors compared:
  Beta(1, 1), Beta(0.5, 0.5) and an informative prior — Beta(2, 8) in
  notebook 03, Beta(10, 1) in notebook 04.
- **Non-stationarity (notebooks 03–04):** a sliding-window variant rebuilds
  each posterior from only the most recent matched observations of that arm
  (window 500 in notebook 03, 200 in notebook 04), and notebook 04 adds a
  discounted variant (γ = 0.99) that decays the chosen arm's α/β toward the
  prior at every update. All Thompson Sampling runs are seeded
  (`seed=42` in notebook 03, `seed=0` in notebook 04), so the reported
  numbers are exactly reproducible.

## Key results

All numbers below are from the executed notebooks in this repository.

**UCB1, 12,000 rounds (notebook 01).** The historically best arm is `Ad_E`
(reward rate 0.1715). Smaller `c` exploits sooner and collects more reward
on matched rounds, at the cost of identifying the best arm later:

| c | Matched rounds | Match rate | Cumulative reward (matches) | Regret proxy | Time to identify best arm |
|---|---|---|---|---|---|
| 0.5 | 1,506 | 0.1255 | **199** | **52.17** | 1,596 |
| 1 | 1,534 | 0.1278 | 185 | 77.75 | 33 |
| 2 | 1,524 | 0.1270 | 190 | 86.13 | 33 |

**UCB1 with context columns, 15,000 rounds (notebook 02).** Again `Ad_E` is
historically best (0.1699), and the same ordering holds: cumulative reward
262 / 223 / 208 for `c = 0.5 / 1 / 2`, regret proxy
2,286.70 / 2,325.70 / 2,340.70, and time to identify the best arm
2,787 / 727 / 815 rounds. (This notebook's regret proxy counts every
non-matching round as a 0 reward, so its magnitude is not comparable with
notebook 01's matched-rounds-only proxy.)

**Thompson Sampling, 18,000 rounds (notebook 03).** `Arm_9` is historically
best (reward rate 0.218) and is by far the most proposed arm under every
prior. The uniform prior does best in this seeded run:

| Prior | Cumulative reward | Matched rounds | Most proposed arm (count) |
|---|---|---|---|
| Beta(1, 1) | **322** | 1,760 | Arm_9 (11,648) |
| Beta(0.5, 0.5) | 316 | 1,708 | Arm_9 (12,144) |
| Informative Beta(2, 8) | 308 | 1,731 | Arm_9 (10,850) |

Standard Thompson Sampling (322) also beats the sliding-window variant
(window 500, **314**) on this log, where the best arm does not clearly change
over time.

**Non-stationary Thompson Sampling, 20,000 rounds (notebook 04).** The best
logged arm by phase is `Arm_9`, `Arm_9`, `Arm_5`, `Arm_5`. With replay
matching, the priors give cumulative rewards of **341** (Beta(1, 1)),
314 (Beta(0.5, 0.5)) and 286 (informative Beta(10, 1) — a strong prior
centred near 0.91 is badly wrong here and slow to correct). Comparing
adaptation strategies under Beta(1, 1): standard **341**, discounted
(γ = 0.99) 323, sliding-window (w = 200) 318. In this single seeded replay
the adaptive variants do not beat standard Thompson Sampling — matched
feedback is sparse, so forgetting old observations also throws away scarce
data. That is a result worth reporting as-is rather than tuning away.

## Repository structure

```
multi-armed-bandits/
├── notebooks/
│   ├── 01_ucb1.ipynb
│   ├── 02_ucb_context.ipynb
│   ├── 03_thompson_sampling.ipynb
│   └── 04_thompson_nonstationary.ipynb
├── data/
│   ├── 01_UCB_12000_rounds.csv
│   ├── 02_UCB_Context_15000.csv
│   ├── 03_Thompson_18000_observations.csv
│   └── 04_Thompson_NonStationary_20000.csv
├── tests/
│   └── test_bandits_toy.py
├── requirements.txt
├── CHANGES.md
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Run each notebook top to bottom; data paths are relative (`../data/...`).
Notebook 03 is the slowest (the sliding-window variant rebuilds posteriors
every round and takes roughly half a minute); the others run in seconds.
Notebook 04 also saves its figures as PNG files next to the notebook.

Validate the update logic on toy examples:

```bash
python tests/test_bandits_toy.py
# OK: UCB1 replay proposes untried arms first and learns only from matched rounds.
# OK: Thompson Sampling posterior counts matched rewards and is seed-reproducible.
# OK: non-stationary Thompson Sampling only credits rewards on matched replay rounds.
```

## Limitations

- **Replay is not an online experiment.** Only rounds where the policy's
  proposal matches the logged arm provide feedback (≈9–13% of rounds), and
  the logs contain no arm-selection probabilities (propensities), so the
  reported rewards and regret proxies are descriptive, not unbiased
  estimates of online performance. A controlled online experiment or
  propensity-weighted evaluation would be stronger.
- **Regret proxies are defined differently** in notebooks 01 (matched rounds
  only, against historical arm rates) and 02 (every non-matching round
  counted as 0 reward); their magnitudes must not be compared across
  notebooks. The same applies to "time to identify the best arm", which is
  defined from the estimated-best-arm history in notebook 01 and from the
  most-proposed arm so far in notebook 02.
- **One seed per setting.** Thompson Sampling and UCB tie-breaking are
  seeded for reproducibility, but differences of a few reward points between
  priors or adaptation strategies are within seed-to-seed noise; averaging
  over many seeds would be needed for firm rankings.
- **Context is not used.** Notebook 02's `device`/`region` columns are
  ignored by standard UCB1; a contextual method (e.g. Linear UCB or
  per-context posteriors) is the natural extension.
- **Adaptation details:** the sliding windows count matched observations
  per arm, not rounds, and the discounted update decays only the chosen
  arm's posterior, not all arms each round. Both choices are kept as
  originally written.

## Author

Ebrahim Hosseini — algorithms, analysis and notebooks. See
[`CHANGES.md`](CHANGES.md) for the fixes applied when packaging this
repository.
