"""Watch a trained SAC agent.

    python watch_sac.py                      # Surfer, seed 0
    python watch_sac.py --seed 2             # another seed
    python watch_sac.py --env Pendulum-v1    # the original environment
    python watch_sac.py --model path/to/model.zip

"""
import argparse

import gymnasium as gym
from stable_baselines3 import SAC

import sys
from pathlib import Path

# surfer_env_gym.py lives in the parent folder of SAC/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import surfer_env_gym  # noqa: F401  registers SurferPendulumGym-v0


def watch(model_path, env_id, episodes):
    """Open the window and play a trained SAC policy for ``episodes``.

    The torque is chosen without exploration noise. ``(FELL)`` is printed
    when the surfer leans past 90 degrees and the episode ends early.
    """
    model = SAC.load(model_path)
    env = gym.make(env_id, render_mode="human")
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done, total, steps = False, 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
        print(f"Episode {ep + 1}: {steps} steps, return {total:.1f}"
              + (" (FELL)" if terminated else ""))
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="SurferPendulumGym-v0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--model", default=None,
                   help="path to a saved model; default is the final run for --env/--seed")
    args = p.parse_args()
    path = args.model or f"models/final/best/{args.env}_s{args.seed}"
    watch(path, args.env, args.episodes)
