"""SAC part of the project.

Run from the project root:

    python outputs/sac/train_sac.py sweep   # small hyperparameter sweep on SurferPendulum-v0
    python outputs/sac/train_sac.py final   # best config, both envs, several seeds
    python outputs/sac/train_sac.py plot    # learning curves + results table

"""
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import surfer_env  # noqa: F401  registers SurferPendulum-v0

OUT = HERE.parent / "outputs"

ENVS = ["SurferPendulum-v0", "Pendulum-v1"]
SEEDS = [0, 1, 2]
FINAL_STEPS = 30_000
SWEEP_STEPS = 20_000
SWEEP_SEEDS = [0, 1]

BEST_HP = dict(learning_rate=3e-4, ent_coef="auto", gamma=0.9)

SWEEP = {
    "lr_1e-4": dict(learning_rate=1e-4),
    "lr_3e-4 (default)": dict(learning_rate=3e-4),
    "lr_1e-3": dict(learning_rate=1e-3),
    "ent_0.01": dict(ent_coef=0.01),
    "ent_0.1": dict(ent_coef=0.1),
    "gamma_0.9": dict(gamma=0.9),
}


def make(env_id):
    """Build the environment and record each episode's return and length."""
    return Monitor(gym.make(env_id))


def train(env_id, seed, steps, tag, hp):
    """Train one SAC agent for ``steps`` and save it under ``models/``.

    Past steps are kept in a replay buffer and reused. Every 2,000 steps
    the current policy is scored on 5 episodes. Those scores are the
    points on the learning curve.
    """
    name = f"{tag}/{env_id}_s{seed}"
    params = dict(learning_rate=3e-4, ent_coef="auto", gamma=0.99)
    params.update(hp)
    model = SAC(
        "MlpPolicy", make(env_id),
        buffer_size=100_000, batch_size=256, learning_starts=1000,
        seed=seed, verbose=0, **params,
    )
    cb = EvalCallback(
        make(env_id), n_eval_episodes=5, eval_freq=2_000,
        log_path=str(ROOT / "logs" / name), deterministic=True,
    )
    model.learn(steps, callback=cb)
    out = ROOT / "models" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    return model


def evaluate(model, env_id, n_episodes=20, seed=1000):
    """Metrics that are comparable across environments."""
    env = gym.make(env_id)
    rets, lens, falls, angs = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, R, L, fell, a = False, 0.0, 0, False, []
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            R += r
            L += 1
            a.append(abs(np.arctan2(obs[1], obs[0])))
            fell = fell or info.get("fallen", False)
            done = term or trunc
        rets.append(R)
        lens.append(L)
        falls.append(fell)
        angs.append(np.mean(a))
    return dict(return_=np.mean(rets), ep_len=np.mean(lens),
                fall_rate=np.mean(falls), mean_abs_angle=np.mean(angs))


def run(tag, configs, envs, seeds, steps):
    """Train each config and seed, then write ``results_<tag>.csv``."""
    rows = []
    for cfg_name, hp in configs.items():
        for env_id in envs:
            for seed in seeds:
                print(f"[{tag}] {cfg_name} | {env_id} | seed {seed}")
                m = train(env_id, seed, steps, f"{tag}/{cfg_name}", hp)
                rows.append(dict(config=cfg_name, env=env_id, seed=seed,
                                 **evaluate(m, env_id)))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"results_{tag}.csv", index=False)
    print(df.groupby(["config", "env"]).mean(numeric_only=True).round(3))
    return df


def plot():
    """Save the SAC learning curves for the surfer and for Pendulum-v1.

    Each line is the mean over the three seeds. The band is one standard
    deviation. The surfer line sits near the top because its reward can
    be positive, while Pendulum-v1 stays negative.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for env_id in ENVS:
        curves = []
        for seed in SEEDS:
            f = ROOT / "logs" / "sac" / "final" / "best" / f"{env_id}_s{seed}" / "evaluations.npz"
            if f.exists():
                d = np.load(f)
                curves.append((d["timesteps"], d["results"].mean(axis=1)))
        if not curves:
            continue
        x = curves[0][0]
        y = np.array([c[1] for c in curves])
        ax.plot(x, y.mean(0), label=env_id)
        ax.fill_between(x, y.mean(0) - y.std(0),
                        y.mean(0) + y.std(0), alpha=0.2)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("SAC learning curves (mean ± std over seeds)")
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "sac_learning_curves.png", dpi=150)

    df = pd.read_csv(OUT / "results_final.csv")
    print(df.groupby("env")[["return_", "ep_len", "fall_rate", "mean_abs_angle"]]
          .agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    if mode == "sweep":
        run("sweep", SWEEP, ["SurferPendulum-v0"], SWEEP_SEEDS, SWEEP_STEPS)
    elif mode == "final":
        # config name "best" is what plot() looks for
        run("final", {"best": BEST_HP}, ENVS, SEEDS, FINAL_STEPS)
    elif mode == "plot":
        plot()
