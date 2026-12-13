"""Surfer environment 
The task is the same as ``surfer_env.py``. This module only follows the
structure of Gymnasium's own environments: sectioned docstring, ``reset`` and
``step`` contract, rendering split into ``_render_gui``, and registration
below the class. The 200-step limit is applied by ``gymnasium.make``.
"""

from __future__ import annotations

import math

import numpy as np

import gymnasium as gym
from gymnasium import Env, spaces
from gymnasium.error import DependencyNotInstalled


def angle_normalize(x: float) -> float:
    """Wrap an angle in radians to the interval [-pi, pi]."""
    return ((x + np.pi) % (2 * np.pi)) - np.pi


class SurferPendulumEnv(Env):
    """Surfer balancing on a wave, built from Pendulum-v1.

    ## Description

    A surfer is an inverted pendulum standing on a moving wave. The agent applies
    a torque to keep the surfer upright. Two sine waves add an extra torque, so
    the balance point keeps shifting.

    Compared with Pendulum-v1:

    - The wave disturbance is the sum of two sine waves.
    - The observation adds the current wave value and its rate of change.
    - Standing inside a small angle earns a bonus. Leaning past ±90° is a fall:
      the reward is reduced and the episode terminates.

    ## Action Space

    The action is a ``ndarray`` with shape ``(1,)`` and dtype ``float32``.
    It is the torque applied to the surfer, in ``[-2.0, 2.0]``.

    ## Observation Space

    The observation is a ``ndarray`` with shape ``(5,)`` and dtype ``float32``.

    | Index | Observation                         | Min  | Max |
    |-------|-------------------------------------|------|-----|
    | 0     | cos(theta)                          | -1   | 1   |
    | 1     | sin(theta)                          | -1   | 1   |
    | 2     | Angular velocity                    | -8   | 8   |
    | 3     | Wave value                          | -2   | 2   |
    | 4     | Wave rate of change                 | -2   | 2   |

    ``theta`` is the lean angle in radians. ``0`` is upright.

    ## Starting State

    ``theta`` is drawn uniformly from ``[-0.2, 0.2]`` and the angular velocity
    from ``[-0.3, 0.3]``. The wave clock and the step counter start at ``0``.

    ## Rewards

    Let ``th`` be the lean wrapped to ``[-pi, pi]``, ``thdot`` the angular
    velocity, and ``u`` the applied torque.

    ``reward = -(th² + 0.1 * thdot² + 0.001 * u²)``

    A bonus of ``+0.5`` is added while ``abs(th) < 0.25``.
    A fall (``abs(th) > pi/2`` after the step) subtracts ``25``.

    ## Episode End

    The episode ends if the following happens:

    - Termination:
        1. The surfer leans past ±90° (``pi/2`` radians) and falls into the water.

    - Truncation (using the time-limit wrapper added by ``gymnasium.make``):
        1. The episode reaches 200 steps.

    ## Information

    ``step()`` returns a dict with the following key:
    - ``fallen``: ``True`` when this step crossed ±90°.

    ``reset()`` returns an empty dict.

    ## Arguments

    ```python
    import gymnasium as gym
    import surfer_env_gym  # registers SurferPendulumGym-v0

    gym.make(
        "SurferPendulumGym-v0",
        render_mode=None,
        g=10.0,
        wave_strength=1.4,
        wave_freq=2.0,
    )
    ```

    * ``g``: gravity, in m/s². Default ``10.0``, the same value as Pendulum-v1.
    * ``wave_strength``: scale of the wave torque. Default ``1.4``.
    * ``wave_freq``: base frequency of the wave. Default ``2.0``.

    ## Version History

    * v0: Pendulum-v1 with a wave disturbance, a five-value observation,
      a balance bonus, and termination on a fall.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        render_mode: str | None = None,
        g: float = 10.0,
        wave_strength: float = 1.4,
        wave_freq: float = 2.0,
    ):
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = g
        self.m = 1.0
        self.l = 1.0

        self.wave_strength = wave_strength
        self.wave_freq = wave_freq
        self.max_steps = 200

        self.render_mode = render_mode
        self.screen_dim = 500
        self.screen = None
        self.clock = None

        self.action_space = spaces.Box(
            low=-self.max_torque, high=self.max_torque, shape=(1,), dtype=np.float32
        )
        high = np.array([1.0, 1.0, self.max_speed, 2.0, 2.0], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-high, high=high, dtype=np.float32)

        self.state = None
        self.t = 0.0
        self.step_count = 0

    def _get_wave(self, t: float) -> tuple[float, float]:
        """Return the wave signal and its rate of change at time ``t``."""
        w1 = math.sin(self.wave_freq * t)
        w2 = 0.4 * math.sin(2.3 * self.wave_freq * t + 0.7)
        wave_val = w1 + w2

        dw1 = math.cos(self.wave_freq * t)
        dw2 = 0.4 * math.cos(2.3 * self.wave_freq * t + 0.7)
        wave_vel = dw1 + dw2
        return float(wave_val), float(wave_vel)

    def _get_obs(self) -> np.ndarray:
        theta, theta_dot = self.state
        wave_val, wave_vel = self._get_wave(self.t)
        return np.array(
            [np.cos(theta), np.sin(theta), theta_dot, wave_val, wave_vel],
            dtype=np.float32,
        )

    def step(self, action):
        th, thdot = self.state
        u = float(np.clip(action, -self.max_torque, self.max_torque)[0])
        wave_val, _ = self._get_wave(self.t)
        wave_torque = self.wave_strength * wave_val

        costs = angle_normalize(th) ** 2 + 0.1 * \
            (thdot ** 2) + 0.001 * (u ** 2)
        balance_bonus = 0.5 if abs(angle_normalize(th)) < 0.25 else 0.0
        reward = float(-costs + balance_bonus)

        newthdot = thdot + (
            3 * self.g / (2 * self.l) * np.sin(th)
            + 3.0 / (self.m * self.l ** 2) * (u + wave_torque)
        ) * self.dt
        newthdot = float(np.clip(newthdot, -self.max_speed, self.max_speed))
        newth = float(angle_normalize(th + newthdot * self.dt))

        self.state = np.array([newth, newthdot], dtype=np.float32)
        self.t += self.dt
        self.step_count += 1

        fallen = bool(abs(newth) > (np.pi / 2.0))
        if fallen:
            reward -= 25.0

        if self.render_mode == "human":
            self.render()
        # truncation is handled by the TimeLimit wrapper added in gymnasium.make
        return self._get_obs(), reward, fallen, False, {"fallen": fallen}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        super().reset(seed=seed)
        self.state = self.np_random.uniform(low=[-0.2, -0.3], high=[0.2, 0.3]).astype(
            np.float32
        )
        self.t = 0.0
        self.step_count = 0

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}

    def render(self):
        if self.render_mode is None:
            if self.spec is not None:
                gym.logger.warn(
                    "You are calling render method without specifying any render mode. "
                    "You can specify the render_mode at initialization, "
                    f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
                )
            return None
        return self._render_gui(self.render_mode)

    def _render_gui(self, mode):
        try:
            import pygame
        except ImportError as e:
            raise DependencyNotInstalled(
                "pygame is not installed, run `pip install pygame`"
            ) from e

        if self.screen is None:
            pygame.init()
            pygame.font.init()
            if mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    (self.screen_dim, self.screen_dim))
                pygame.display.set_caption(
                    "Surfer na fali (Custom Pendulum-v1)")
            else:
                self.screen = pygame.Surface(
                    (self.screen_dim, self.screen_dim))

        if self.clock is None:
            self.clock = pygame.time.Clock()

        w = self.screen_dim
        h = self.screen_dim
        surf = pygame.Surface((w, h))

        for y in range(h):
            t_sky = y / h
            r = int(125 * (1 - t_sky) + 224 * t_sky)
            g_col = int(198 * (1 - t_sky) + 245 * t_sky)
            b_col = int(245 * (1 - t_sky) + 255 * t_sky)
            pygame.draw.line(surf, (r, g_col, b_col), (0, y), (w, y))

        sun_pos = (410, 90)
        glow_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (255, 240, 170, 55), sun_pos, 58)
        pygame.draw.circle(glow_surf, (255, 232, 130, 95), sun_pos, 40)
        surf.blit(glow_surf, (0, 0))
        pygame.draw.circle(surf, (255, 246, 195), sun_pos, 26)

        cloud_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        drift = (self.t * 12) % (w + 160) - 80
        for cx_off, cy_base, scale in [(drift - 120, 85, 1.0), (drift + 110, 130, 0.75)]:
            pygame.draw.ellipse(
                cloud_surf, (255, 255, 255, 175), (cx_off,
                                                   cy_base, 95 * scale, 28 * scale)
            )
            pygame.draw.ellipse(
                cloud_surf,
                (255, 255, 255, 200),
                (cx_off + 20 * scale, cy_base - 12 * scale, 55 * scale, 34 * scale),
            )
        surf.blit(cloud_surf, (0, 0))

        base_y = 335
        back_wave = [(0, h)]
        for x in range(0, w + 10, 10):
            ph = (x / 90.0) - (self.t * self.wave_freq * 0.8) + 1.1
            y = base_y - 22 - 18 * math.sin(ph) - 7 * math.sin(2.1 * ph)
            back_wave.append((x, y))
        back_wave.append((w, h))
        pygame.draw.polygon(surf, (38, 148, 196), back_wave)

        front_crest = []
        front_poly = [(0, h)]
        for x in range(0, w + 8, 8):
            phase = (x / 75.0) - (self.t * self.wave_freq)
            y = base_y - 26 * math.sin(phase) - 10 * \
                math.sin(2.3 * phase + 0.7)
            front_crest.append((x, y))
            front_poly.append((x, y))
        front_poly.append((w, h))

        water_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.polygon(water_surf, (12, 92, 156, 245), front_poly)
        top_band = [(0, h)] + [(x, y + 38) for x, y in front_crest] + [(w, h)]
        pygame.draw.polygon(water_surf, (24, 152, 204, 140), top_band)
        surf.blit(water_surf, (0, 0))

        pygame.draw.lines(surf, (235, 250, 255), False, front_crest, 5)
        for i, (fx, fy) in enumerate(front_crest[::3]):
            if (i + int(self.t * 15)) % 2 == 0:
                pygame.draw.circle(surf, (255, 255, 255),
                                   (int(fx), int(fy - 3)), 3)

        cx = w // 2
        center_phase = (cx / 75.0) - (self.t * self.wave_freq)
        cy = int(
            base_y - 26 * math.sin(center_phase) - 10 *
            math.sin(2.3 * center_phase + 0.7)
        )
        slope = -0.35 * math.cos(center_phase)

        cos_s, sin_s = math.cos(slope), math.sin(slope)
        half_len = 52
        half_thick = 6
        p_tail = (cx - cos_s * half_len, cy - sin_s * half_len - 2)
        p_nose = (cx + cos_s * half_len, cy + sin_s * half_len - 5)
        board_pts = [
            (p_tail[0] - sin_s * half_thick, p_tail[1] + cos_s * half_thick),
            (p_nose[0] - sin_s * (half_thick * 0.6),
             p_nose[1] + cos_s * (half_thick * 0.6)),
            (p_nose[0] + sin_s * (half_thick * 0.6),
             p_nose[1] - cos_s * (half_thick * 0.6)),
            (p_tail[0] + sin_s * half_thick, p_tail[1] - cos_s * half_thick),
        ]
        pygame.draw.polygon(surf, (255, 190, 11), board_pts)
        pygame.draw.polygon(surf, (215, 130, 0), board_pts, 2)
        pygame.draw.line(
            surf,
            (230, 57, 70),
            (cx - cos_s * 18, cy - sin_s * 18 - 3),
            (cx + cos_s * 18, cy + sin_s * 18 - 4),
            3,
        )

        th, _ = self.state
        foot_x, foot_y = cx, cy - 5
        hip_x = foot_x + math.sin(th * 0.85) * 48
        hip_y = foot_y - math.cos(th * 0.85) * 48
        shoulder_x = hip_x + math.sin(th) * 52
        shoulder_y = hip_y - math.cos(th) * 52
        head_x = shoulder_x + math.sin(th) * 20
        head_y = shoulder_y - math.cos(th) * 20

        pygame.draw.line(surf, (29, 53, 87),
                         (foot_x, foot_y), (hip_x, hip_y), 10)
        pygame.draw.line(surf, (230, 57, 70), (hip_x, hip_y),
                         (shoulder_x, shoulder_y), 12)

        arm_spread = 34
        left_hand = (
            shoulder_x - math.cos(th) * arm_spread,
            shoulder_y - math.sin(th) * arm_spread + 8,
        )
        right_hand = (
            shoulder_x + math.cos(th) * arm_spread,
            shoulder_y + math.sin(th) * arm_spread + 8,
        )
        pygame.draw.line(surf, (230, 57, 70),
                         (shoulder_x, shoulder_y), left_hand, 6)
        pygame.draw.line(surf, (230, 57, 70),
                         (shoulder_x, shoulder_y), right_hand, 6)
        pygame.draw.circle(surf, (255, 205, 160),
                           (int(left_hand[0]), int(left_hand[1])), 5)
        pygame.draw.circle(surf, (255, 205, 160),
                           (int(right_hand[0]), int(right_hand[1])), 5)
        pygame.draw.circle(surf, (255, 205, 160),
                           (int(head_x), int(head_y)), 12)
        pygame.draw.circle(surf, (180, 120, 80),
                           (int(head_x), int(head_y)), 12, 2)

        font = pygame.font.SysFont("arial", 16, bold=True)
        hud_bg = pygame.Surface((195, 72), pygame.SRCALPHA)
        pygame.draw.rect(hud_bg, (15, 23, 42, 155),
                         (0, 0, 195, 72), border_radius=8)
        surf.blit(hud_bg, (12, 12))

        angle_deg = math.degrees(th)
        status = "UPADEK!" if abs(th) > math.pi / 2 else "BALANS"
        status_col = (255, 107, 107) if status == "UPADEK!" else (
            134, 239, 172)

        surf.blit(font.render(
            f"Kat: {angle_deg:+.1f} deg", True, (248, 250, 252)), (22, 18))
        surf.blit(
            font.render(
                f"Krok: {self.step_count}/{self.max_steps}", True, (248, 250, 252)),
            (22, 38),
        )
        surf.blit(font.render(f"Status: {status}", True, status_col), (22, 56))

        self.screen.blit(surf, (0, 0))

        if mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
        )

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.screen = None


gym.register(
    id="SurferPendulumGym-v0",
    entry_point="surfer_env_gym:SurferPendulumEnv",
    max_episode_steps=200,
)


if __name__ == "__main__":
    from gymnasium.wrappers import TimeLimit

    env = TimeLimit(SurferPendulumEnv(
        render_mode="human"), max_episode_steps=200)
    obs, _ = env.reset(seed=42)
    for _ in range(300):
        obs, reward, terminated, truncated, info = env.step(
            env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
