"""Compare PPO, SAC and TD3 returns on the surfer.

    .venv/bin/python outputs/hypothesis_tests.py

Each seed is one score. The question is whether the three algorithms
score the same, or whether at least one is different.

PPO and TD3 come from outputs/. SAC comes from the SAC/ folder.
Only the surfer rows are used. Pendulum-v1 rows are left out.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "hypothesis_returns.png"
ALPHA = 0.05

# Env id is whatever the results file actually stored.
SOURCES = {
    "PPO": (ROOT / "outputs/ppo/outputs/results_ppo_final.csv", "SurferPendulumGym-v0"),
    "TD3": (ROOT / "outputs/td3/outputs/results_td3_final.csv", "SurferPendulumGym-v0"),
    "SAC": (ROOT / "SAC/results_final.csv", "SurferPendulum-v0"),
}


def returns(path, env_id):
    df = pd.read_csv(path)
    scores = df.loc[df["env"] == env_id, "return_"].astype(float)
    if scores.empty:
        raise SystemExit(f"No rows for {env_id} in {path}")
    return scores.to_numpy()


def main():
    groups = {name: returns(path, env_id) for name, (path, env_id) in SOURCES.items()}
    for name, scores in groups.items():
        print(f"{name}: {', '.join(f'{s:.1f}' for s in scores)}  mean {scores.mean():.1f}")

    anova = stats.f_oneway(*groups.values())
    kruskal = stats.kruskal(*groups.values())
    print()
    print(f"ANOVA (parametric)         p = {anova.pvalue:.4f}")
    print(f"Kruskal-Wallis (non-param) p = {kruskal.pvalue:.4f}")
    print(f"Reject 'same score' at {ALPHA}?  ANOVA {anova.pvalue < ALPHA}, Kruskal {kruskal.pvalue < ALPHA}")

    names = list(groups)
    print()
    print("Pairs")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            t = stats.ttest_ind(groups[a], groups[b], equal_var=False)
            u = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
            print(f"  {a} vs {b}:  Welch t p = {t.pvalue:.4f}   Mann-Whitney p = {u.pvalue:.4f}")

    save_plot(groups)


def save_plot(groups):
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (name, scores) in enumerate(groups.items()):
        ax.scatter([i] * len(scores), scores, s=60, zorder=3)
        ax.hlines(scores.mean(), i - 0.2, i + 0.2, colors="black", linewidths=2, zorder=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(list(groups))
    ax.set_ylabel("return")
    ax.set_title("Surfer return, one point per seed")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"\nPlot: {OUT}")


if __name__ == "__main__":
    main()
