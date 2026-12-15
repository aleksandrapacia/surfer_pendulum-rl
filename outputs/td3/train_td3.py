import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import surfer_env_gym  # noqa: F401  registers SurferPendulumGym-v0

ENVS = ["SurferPendulumGym-v0", "Pendulum-v1"]
OUT = HERE.parent / "outputs"
SEEDS = [0, 1, 2]
FINAL_STEPS = 30_000
SWEEP_STEPS = 20_000
SWEEP_SEEDS = [0, 1]

BEST_HP = dict(learning_rate=3e-4, noise_sigma=0.1, policy_delay=2, gamma=0.99)

SWEEP = {
    "lr_1e-3 (default)": dict(learning_rate=1e-3),
    "lr_3e-4": dict(learning_rate=3e-4),
    "noise_0.1": dict(learning_rate=3e-4, noise_sigma=0.1),
}


def make(env_id, render_mode=None):
    """Build the environment and record each episode's return and length.

    render_mode="human" opens the pygame window. Training leaves it unset.
    """
    return Monitor(gym.make(env_id, render_mode=render_mode))


def train(env_id, seed, steps, tag, hp):
    """Train one TD3 agent for ``steps`` and save it under models/.

    Past steps are kept in a replay buffer and reused. Gaussian noise is
    added to the torque only while training, so the agent tries nearby
    actions. Every 2,000 steps the policy is scored on 5 episodes with
    that noise turned off. Those scores are the points on the learning curve.
    """
    name = f"td3/{tag}/{env_id}_s{seed}"
    params = dict(learning_rate=1e-3, noise_sigma=0.2, policy_delay=2, gamma=0.99)
    params.update(hp)
    sigma = params.pop("noise_sigma")

    env = make(env_id)
    eval_env = make(env_id)
    noise = NormalActionNoise(
        mean=np.zeros(1, dtype=np.float32),
        sigma=sigma * np.ones(1, dtype=np.float32),
    )
    model = TD3(
        "MlpPolicy",
        env,
        buffer_size=100_000,
        batch_size=100,
        learning_starts=1000,
        action_noise=noise,
        seed=seed,
        verbose=0,
        **params,
    )
    log_dir = ROOT / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    cb = EvalCallback(
        eval_env,
        n_eval_episodes=5,
        eval_freq=2_000,
        log_path=str(log_dir),
        deterministic=True,
    )
    model.learn(steps, callback=cb)
    out = ROOT / "models" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    env.close()
    eval_env.close()
    return model


def _rollout_metrics(env, act_fn, n_episodes=20, seed=1000):
    """Play n_episodes and average return, length, fall rate, and lean.

    act_fn chooses the torque from the current observation. The lean is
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
            fell = fell or bool(info.get("fallen", False))
            done = term or trunc
        rets.append(R)
        lens.append(L)
        falls.append(fell)
        angs.append(np.mean(a))
    return dict(
        return_=np.mean(rets),
        ep_len=np.mean(lens),
        fall_rate=np.mean(falls),
        mean_abs_angle=np.mean(angs),
    )


def evaluate(model, env_id, n_episodes=20, seed=1000):
    """Score a trained policy on n_episodes, with exploration noise off."""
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
    """Train each config and seed, then write results_td3_<tag>.csv """
    rows = []
    for cfg_name, hp in configs.items():
        for env_id in envs:
            for seed in seeds:
                print(f"[{tag}] {cfg_name} | {env_id} | seed {seed}")
                m = train(env_id, seed, steps, f"{tag}/{cfg_name}", hp)
                rows.append(
                    dict(config=cfg_name, env=env_id, seed=seed, **evaluate(m, env_id))
                )
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"results_td3_{tag}.csv", index=False)
    print(df.groupby(["config", "env"]).mean(numeric_only=True).round(3))
    return df


def _find_eval_file(env_id, seed):
    """Return the learning-curve file for one seed, or None if it is missing.

    Older runs saved the log in a different folder, so a few paths are tried.
    """
    candidates = [
        ROOT / "logs" / "td3" / "final" / "best" / f"{env_id}_s{seed}" / "evaluations.npz",
        ROOT / "logs" / "td3" / "final" / f"{env_id}_s{seed}" / "evaluations.npz",
        ROOT / "logs_td3" / "final" / "best" / f"{env_id}_s{seed}" / "evaluations.npz",
    ]
    return next((p for p in candidates if p.exists()), None)


def plot():
    """Save the TD3 learning curves for the surfer and for Pendulum-v1.

    Each solid line is the mean over the three seeds. The band is one
    standard deviation. Each dashed line is an agent that picks a torque
    at random in that same environment.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["C0", "C1"]
    for idx, env_id in enumerate(ENVS):
        curves = []
        for seed in SEEDS:
            f = _find_eval_file(env_id, seed)
            if f is not None:
                d = np.load(f)
                curves.append((d["timesteps"], d["results"].mean(axis=1)))
        if not curves:
            continue
        x = curves[0][0]
        y = np.array([c[1] for c in curves])
        color = colors[idx % len(colors)]
        ax.plot(x, y.mean(0), color=color, label=f"{env_id} (TD3)")
        ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=color, alpha=0.2)

        random_stats = evaluate_random(env_id)
        ax.axhline(
            random_stats["return_"],
            color=color,
            linestyle="--",
            alpha=0.7,
            label=f"{env_id} (random)",
        )
        print(f"random [{env_id}]", {k: round(v, 3) for k, v in random_stats.items()})

    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("TD3 learning curves (mean ± std over seeds)")
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "td3_learning_curves.png", dpi=150)
    plt.close(fig)

    csv_candidates = [
        OUT / "results_td3_final.csv",
        ROOT / "results_td3_final.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        print(
            df.groupby("env")[["return_", "ep_len", "fall_rate", "mean_abs_angle"]]
            .agg(["mean", "std"])
            .round(3)
        )


def watch(seed=0, episodes=5):
    """Open the surfer window and play a trained TD3 policy."""
    candidates = [
        ROOT / "models" / "td3" / "final" / "best" / f"SurferPendulumGym-v0_s{seed}.zip",
        ROOT / "models" / "td3" / "final" / f"SurferPendulumGym-v0_s{seed}.zip",
        ROOT / "models_td3" / "final" / "best" / f"SurferPendulumGym-v0_s{seed}.zip",
    ]
    model_path = next((p for p in candidates if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError(f"Brak zapisanego modelu dla seed={seed}")
    model = TD3.load(model_path)
    env = gym.make("SurferPendulumGym-v0", render_mode="human")
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        done = False
        total = 0.0
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, _ = env.step(act)
            total += reward
            done = term or trunc
        print(f"episode {episode}: return {total:.1f}")
    env.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    if mode == "sweep":
        run("sweep", SWEEP, ["SurferPendulumGym-v0"], SWEEP_SEEDS, SWEEP_STEPS)
    elif mode == "final":
        run("final", {"best": BEST_HP}, ENVS, SEEDS, FINAL_STEPS)
    elif mode == "plot":
        plot()
    elif mode == "watch":
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        watch(seed, episodes=5)
