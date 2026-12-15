"""Week 2: PPO agent on SurferPendulumGym-v0.

Run from the project root:

    python outputs/ppo/train_ppo.py sweep   # try the hyperparameters below
    python outputs/ppo/train_ppo.py final   # train BEST_HP on three seeds
    python outputs/ppo/train_ppo.py plot    # learning curve against random actions
    python outputs/ppo/train_ppo.py watch   # pygame window of the trained surfer

The environment is only SurferPendulumGym-v0 from surfer_env_gym.py.

"""
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
if not (ROOT / "surfer_env_gym.py").exists():
    ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import surfer_env_gym  # noqa: F401  registers SurferPendulumGym-v0

ENV_ID = "SurferPendulumGym-v0"
OUT = ROOT / "outputs" / "ppo" / "outputs"
SEEDS = [0, 1, 2]
FINAL_STEPS = 30_000
SWEEP_STEPS = 20_000
SWEEP_SEEDS = [0, 1]

BEST_HP = dict(learning_rate=1e-3, ent_coef=0.0, gamma=0.99)

# 6 settings to try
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
    """Train one PPO agent for ``steps`` and save it under ``models/``.

    Every 2,000 steps the current policy is scored on 5 episodes.
    Those scores are the points on the learning curve.
    """
    name = f"ppo/{tag}/{env_id}_s{seed}"
    params = dict(learning_rate=3e-4, ent_coef=0.0, gamma=0.99)
    params.update(hp)

    model = PPO(
        "MlpPolicy", make(env_id),
        n_steps=2048, batch_size=64, n_epochs=10,
        gae_lambda=0.95, clip_range=0.2,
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


def _rollout_metrics(env, act_fn, n_episodes=20, seed=1000):
    """Play ``n_episodes`` and average return, length, fall rate, and lean.

    ``act_fn`` chooses the torque from the current observation. The lean is
    the absolute angle recovered from cos and sin, in radians.
    """
    rets, lens, falls, angs = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, R, L, fell, a = False, 0.0, 0, False, []
        while not done:
            obs, r, term, trunc, info = env.step(act_fn(obs))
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


def evaluate(model, env_id, n_episodes=20, seed=1000):
    """Metrics for a trained policy."""
    env = gym.make(env_id)
    stats = _rollout_metrics(
        env,
        lambda obs: model.predict(obs, deterministic=True)[0],
        n_episodes,
        seed,
    )
    env.close()
    return stats


def evaluate_random(env_id, n_episodes=20, seed=1000):
    """Same metrics with no learning: each torque is drawn at random."""
    env = gym.make(env_id)
    stats = _rollout_metrics(env, lambda obs: env.action_space.sample(), n_episodes, seed)
    env.close()
    return stats


def run(tag, configs, envs, seeds, steps):
    """Train each config and seed, then write ``results_ppo_<tag>.csv``."""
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
    df.to_csv(OUT / f"results_ppo_{tag}.csv", index=False)
    print(df.groupby(["config", "env"]).mean(numeric_only=True).round(3))
    return df


def plot():
    """Save the learning curve of the final PPO runs against random actions.

    The line is the mean over the three seeds. The band is one standard
    deviation. The dashed line is an agent that picks a torque at random.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    curves = []
    for seed in SEEDS:
        f = ROOT / f"logs/ppo/final/best/{ENV_ID}_s{seed}/evaluations.npz"
        if f.exists():
            d = np.load(f)
            curves.append((d["timesteps"], d["results"].mean(axis=1)))
    if curves:
        x = curves[0][0]
        y = np.array([c[1] for c in curves])
        ax.plot(x, y.mean(0), label="PPO")
        ax.fill_between(x, y.mean(0) - y.std(0),
                        y.mean(0) + y.std(0), alpha=0.2)

    random_stats = evaluate_random(ENV_ID)
    ax.axhline(random_stats["return_"], color="0.4", linestyle="--",
               label="random (no learning)")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("SurferPendulumGym-v0: PPO vs random actions")
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ppo_learning_curves.png", dpi=150)

    print("random", {k: round(v, 3) for k, v in random_stats.items()})
    df = pd.read_csv(OUT / "results_ppo_final.csv")
    df = df[df["env"] == ENV_ID]
    print(df.groupby("env")[["return_", "ep_len", "fall_rate", "mean_abs_angle"]]
          .agg(["mean", "std"]).round(3))


def watch(seed=0, episodes=5):
    """Open the surfer window and play the trained PPO policy."""
    model_path = ROOT / "models" / "ppo" / "final" / "best" / f"{ENV_ID}_s{seed}"
    model = PPO.load(model_path)
    env = gym.make(ENV_ID, render_mode="human")
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        print(f"episode {episode}: return {total:.1f}")
    env.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    if mode == "sweep":
        run("sweep", SWEEP, ["SurferPendulumGym-v0"], SWEEP_SEEDS, SWEEP_STEPS)
    elif mode == "final":
        run("final", {"best": BEST_HP}, [ENV_ID], SEEDS, FINAL_STEPS)
    elif mode == "plot":
        plot()
    elif mode == "watch":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        watch(seed)
