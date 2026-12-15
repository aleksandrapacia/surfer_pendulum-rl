from __future__ import annotations
"""Surfer environment 
The task is the same as ``surfer_env.py``. This module only follows the
structure of Gymnasium's own environments: sectioned docstring, ``reset`` and
``step`` contract, rendering split into ``_render_gui``, and registration
below the class. The 200-step limit is applied by ``gymnasium.make``.
"""


import math

import numpy as np

import gymnasium as gym
from gymnasium import Env, spaces
from gymnasium.error import DependencyNotInstalled


def angle_normalize(x: float) -> float:
    """Wrap an angle in radians to the interval [-pi, pi]."""
    return ((x + np.pi) % (2 * np.pi)) - np.pi


class SurferPendulumEnv(Env):
    """A surfer balancing on a wave. Built from Gymnasium's Pendulum-v1.

    The surfer is a pole that starts almost upright. The agent applies a
    torque to keep it there. Two sine waves push the pole, so the balance
    point keeps moving.

    What changed from Pendulum-v1:

    - A wave, the sum of two sine waves, adds an extra torque.
    - The agent also sees the wave and how fast the wave is changing.
    - Staying close to upright earns a bonus of +0.5.
    - Leaning past 90 degrees is a fall: 25 points are subtracted and the
      episode ends.

    Action
        One number, the torque, between -2 and 2.

    What the agent sees
        Five numbers. An angle of 0 means upright.

        0. cos of the lean, from -1 to 1
        1. sin of the lean, from -1 to 1
        2. angular velocity, from -8 to 8
        3. wave value, from -2 to 2
        4. how fast the wave is changing, from -2 to 2

    Start
        The lean is drawn at random between -0.2 and 0.2 radians
        (about ±11 degrees). The angular velocity is drawn between
        -0.3 and 0.3. The wave clock starts at 0.

    Reward
        Formula for reward in presentation

        The cost is 0 when the pole is upright, still, and no torque is
        used. Leaning, spinning, or pushing makes it negative. A bonus of
        +0.5 is added while the lean stays under 0.25 radians (about 14
        degrees). A fall subtracts 25.

    When the episode ends
        The surfer leans past ±90 degrees and falls, or 200 steps pass.
        Gymnasium stops the episode at 200 steps.

        step() reports fallen=True on the step that crossed 90 degrees.
        reset() reports no extra information.

    Settings
        g is gravity. Default 10, the same as Pendulum-v1.
        wave_strength is how hard the wave pushes. Default 1.4.
        wave_freq is how fast the wave repeats. Default 2.0.

        import gymnasium as gym
        import surfer_env_gym  # registers SurferPendulumGym-v0
        gym.make("SurferPendulumGym-v0")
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
        """Set the pole, the wave, and the limits of what the agent can do.

        The action is one torque in [-2, 2]. The observation is five numbers:
        cos and sin of the lean, angular velocity, the wave, and how fast
        the wave is changing.
        """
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
        """Return the wave signal and its rate of change at time."""
        w1 = math.sin(self.wave_freq * t)
        w2 = 0.4 * math.sin(2.3 * self.wave_freq * t + 0.7)
        wave_val = w1 + w2

        dw1 = math.cos(self.wave_freq * t)
        dw2 = 0.4 * math.cos(2.3 * self.wave_freq * t + 0.7)
        wave_vel = dw1 + dw2
        return float(wave_val), float(wave_vel)

    def _get_obs(self) -> np.ndarray:
        """Return the five numbers the agent sees right now."""
        theta, theta_dot = self.state
        wave_val, wave_vel = self._get_wave(self.t)
        return np.array(
            [np.cos(theta), np.sin(theta), theta_dot, wave_val, wave_vel],
            dtype=np.float32,
        )

    def step(self, action):
        """Move the pole one step, then return what the agent sees and the reward.

        The wave torque is added to the agent's torque. The reward penalises
        lean, spin, and effort, and adds 0.5 while the lean stays under
        0.25 radians. Past plus/minus 90 degrees the reward drops by 25 and the
        episode ends. The fourth return value stays False because the
        200-step limit is applied by gymnasium.make, not here.
        """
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
        """Start a new episode near upright and return the first observation.

        The lean is random in [-0.2, 0.2] radians and the angular velocity
        in [-0.3, 0.3]. The wave clock goes back to 0.
        """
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
        """Draw the current frame, or warn if no render mode was chosen."""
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
        """Draw the sky, the wave, the pole, and the angle and step readout.

        ``mode="human"`` updates the pygame window. Any other mode returns
        the frame as an image array.
        """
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
        status = "FAILURE!" if abs(th) > math.pi / 2 else "BALANCED"
        status_col = (255, 107, 107) if status == "FAILURE!" else (134, 239, 172)

        surf.blit(font.render(f"Degree: {angle_deg:+.1f} deg", True, (248, 250, 252)), (22, 18))
        surf.blit(
            font.render(f"Step: {self.step_count}/{self.max_steps}", True, (248, 250, 252)),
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
        """Close the pygame window if one was opened."""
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
