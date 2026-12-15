import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from surfer_env import SurferPendulumEnv

def verify_env():
    """Check that the older surfer environment follows the Gymnasium rules.

    This uses ``surfer_env.py`` (``SurferPendulum-v0``), not
    ``surfer_env_gym.py``.
    """
    env = SurferPendulumEnv()
    check_env(env, warn=True)
    print("check_env was a success.")

def watch_random_agent(steps: int = 300):
    """Open the window and apply a random torque for steps steps.

    There is no trained agent here. When the surfer falls or the episode
    reaches its limit, a new episode starts.
    """
    env = SurferPendulumEnv(render_mode="human")
    obs, _ = env.reset(seed=42)

    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()

    env.close()

gym.register(
    id="SurferPendulum-v0",
    entry_point="surfer_env:SurferPendulumEnv",
)
if __name__ == "__main__":
    verify_env()
    watch_random_agent()
