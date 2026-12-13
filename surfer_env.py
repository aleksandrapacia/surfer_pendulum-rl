import math
from typing import Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces
"""
WEEK 1
Modifications:
-envirnomne nt: pendulum-v
-modifi
-reset,step follow gymnasium api, environment registered, check_env
"""
def angle_normalize(x: float) -> float:
    return ((x + np.pi) % (2 * np.pi)) - np.pi

"""
What creates the environment (add full description + modifications, use from github, and put under the class)
"""
class SurferPendulumEnv(gym.Env): 
    """
    Modifications:
    Zmodyfikowane środowisko Pendulum-v1 jako 'Surfer na fali':
    - Zewnętrzne zakłócenia od fali (suma dwóch fal sinusoidalnych) wytrącają surfera z równowagi.
    - Rozszerzona przestrzeń obserwacji o informację o aktualnej fali i jej zmianie.
    - Zmodyfikowana nagroda (bonus za strefę równowagi) oraz warunek upadku do wody (terminated).
    """
    gym.register( # shouldn't it be make???
    id="SurferPendulum-v0",
    entry_point="surfer_env:SurferPendulumEnv",
)
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        g: float = 10.0,
        wave_strength: float = 1.4,
        wave_freq: float = 2.0,
    ):
        super().__init__()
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

        # constant action and observation spaces
        self.action_space = spaces.Box(
            low=-self.max_torque, high=self.max_torque, shape=(1,), dtype=np.float32
        )

        # observation space: [cos(theta), sin(theta), theta_dot, wave_val, wave_vel]
        
        high = np.array([1.0, 1.0, self.max_speed, 2.0, 2.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.state = None
        self.t = 0.0
        self.step_count = 0

    def _get_wave(self, t: float) -> tuple[float, float]:
        """Returns the wave signal and its rate of change at time t."""
        w1 = math.sin(self.wave_freq * t)
        w2 = 0.4 * math.sin(2.3 * self.wave_freq * t + 0.7)
        wave_val = w1 + w2

        dw1 = math.cos(self.wave_freq * t)
        dw2 = 0.4 * math.cos(2.3 * self.wave_freq * t + 0.7)
        wave_vel = dw1 + dw2
        return float(wave_val), float(wave_vel)
    #returns the current observation of the environment, including the pendulum's angle, angular velocity, and wave information.
    def _get_obs(self) -> np.ndarray:
        theta, theta_dot = self.state
        wave_val, wave_vel = self._get_wave(self.t)
        return np.array(
            [np.cos(theta), np.sin(theta), theta_dot, wave_val, wave_vel],
            dtype=np.float32,
        )
    #resets the environment to an initial state, randomizing the pendulum's angle and angular velocity, and returns the initial observation.
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.state = self.np_random.uniform(low=[-0.2, -0.3], high=[0.2, 0.3]).astype(
            np.float32
        )
        self.t = 0.0
        self.step_count = 0

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}
    #The step function takes an action as input, updates the pendulum's state based on the physics of the system and the wave disturbance, calculates the reward, checks for termination conditions (falling or reaching max steps), and returns the new observation, reward, termination status, truncation status, and additional info.
    def step(self, action):
        th, thdot = self.state
        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        u = float(np.clip(action, -self.max_torque, self.max_torque)[0])
        wave_val, _ = self._get_wave(self.t)
        wave_torque = self.wave_strength * wave_val
#costs are calculated based on the normalized angle, angular velocity, and applied torque. A balance bonus is added if the pendulum's angle is within a certain range. The reward is then computed as the negative of the costs plus any balance bonus.
        costs = angle_normalize(th) ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
        balance_bonus = 0.5 if abs(angle_normalize(th)) < 0.25 else 0.0
        reward = float(-costs + balance_bonus)
#newthdot is calculated based on the current angular velocity (thdot), the gravitational force, the applied torque (u), and the wave-induced torque. The new angular velocity is clipped to the maximum speed, and the new angle (newth) is updated accordingly. The state is then updated with these new values, and the time and step count are incremented. The function checks if the pendulum has fallen (angle exceeds ±90 degrees) and sets the terminated flag accordingly. If the maximum number of steps is reached, the truncated flag is set. Finally, if rendering is enabled, the environment is rendered before returning the observation, reward, termination status, truncation status, and additional info.
        newthdot = thdot + (
            3 * g / (2 * l) * np.sin(th) + 3.0 / (m * l ** 2) * (u + wave_torque)
        ) * dt
        newthdot = float(np.clip(newthdot, -self.max_speed, self.max_speed))
        newth = float(angle_normalize(th + newthdot * dt))

        self.state = np.array([newth, newthdot], dtype=np.float32)
        self.t += dt
        self.step_count += 1

        fallen = bool(abs(newth) > (np.pi / 2.0))
        terminated = fallen
        if fallen:
            reward -= 25.0

        truncated = bool(self.step_count >= self.max_steps)

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, {"fallen": fallen}
#renders the environment using Pygame, drawing the sky, sun, clouds, waves, surfboard, and surfer based on the current state of the pendulum and wave. It also displays a HUD with the angle, step count, and status (balance or fall). The function returns the rendered frame as an RGB array if the render mode is not "human".
    def render(self):
        if self.render_mode is None:
            return None

        import pygame

        if self.screen is None:
            pygame.init()
            pygame.font.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((self.screen_dim, self.screen_dim))
                pygame.display.set_caption("Surfer na fali (Custom Pendulum-v1)")
            else:
                self.screen = pygame.Surface((self.screen_dim, self.screen_dim))

        if self.clock is None:
            self.clock = pygame.time.Clock()

        w = self.screen_dim
        h = self.screen_dim
        surf = pygame.Surface((w, h))

        # 1. gradient of the sky(from light blue to white)
        for y in range(h):
            t_sky = y / h
            r = int(125 * (1 - t_sky) + 224 * t_sky)
            g_col = int(198 * (1 - t_sky) + 245 * t_sky)
            b_col = int(245 * (1 - t_sky) + 255 * t_sky)
            pygame.draw.line(surf, (r, g_col, b_col), (0, y), (w, y))

        # sun with glow effect
        sun_pos = (410, 90)
        glow_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (255, 240, 170, 55), sun_pos, 58)
        pygame.draw.circle(glow_surf, (255, 232, 130, 95), sun_pos, 40)
        surf.blit(glow_surf, (0, 0))
        pygame.draw.circle(surf, (255, 246, 195), sun_pos, 26)

        #clouds with transparency and movement based on time
        cloud_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        drift = (self.t * 12) % (w + 160) - 80
        for cx_off, cy_base, scale in [(drift - 120, 85, 1.0), (drift + 110, 130, 0.75)]:
            pygame.draw.ellipse(cloud_surf, (255, 255, 255, 175), (cx_off, cy_base, 95 * scale, 28 * scale))
            pygame.draw.ellipse(cloud_surf, (255, 255, 255, 200), (cx_off + 20 * scale, cy_base - 12 * scale, 55 * scale, 34 * scale))
        surf.blit(cloud_surf, (0, 0))

        # 2. Background wave (darker blue) with a different frequency and phase to create a parallax effect
        base_y = 335
        back_wave = [(0, h)]
        for x in range(0, w + 10, 10):
            ph = (x / 90.0) - (self.t * self.wave_freq * 0.8) + 1.1
            y = base_y - 22 - 18 * math.sin(ph) - 7 * math.sin(2.1 * ph)
            back_wave.append((x, y))
        back_wave.append((w, h))
        pygame.draw.polygon(surf, (38, 148, 196), back_wave)

        # 3. main wave (front) with a brighter color and more pronounced peaks
        front_crest = []
        front_poly = [(0, h)]
        for x in range(0, w + 8, 8):
            phase = (x / 75.0) - (self.t * self.wave_freq)
            y = base_y - 26 * math.sin(phase) - 10 * math.sin(2.3 * phase + 0.7)
            front_crest.append((x, y))
            front_poly.append((x, y))
        front_poly.append((w, h))

        water_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.polygon(water_surf, (12, 92, 156, 245), front_poly)
        # light blue band on top of the wave to simulate foam and transparency
        top_band = [(0, h)] + [(x, y + 38) for x, y in front_crest] + [(w, h)]
        pygame.draw.polygon(water_surf, (24, 152, 204, 140), top_band)
        surf.blit(water_surf, (0, 0))

        # foam effect on the wave crest with small white circles to simulate bubbles and splashes
        pygame.draw.lines(surf, (235, 250, 255), False, front_crest, 5)
        for i, (fx, fy) in enumerate(front_crest[::3]):
            if (i + int(self.t * 15)) % 2 == 0:
                pygame.draw.circle(surf, (255, 255, 255), (int(fx), int(fy - 3)), 3)

        # 4. Surfboard (slightly tilted to match the wave slope)
        cx = w // 2
        center_phase = (cx / 75.0) - (self.t * self.wave_freq)
        cy = int(base_y - 26 * math.sin(center_phase) - 10 * math.sin(2.3 * center_phase + 0.7))
        slope = -0.35 * math.cos(center_phase)

        cos_s, sin_s = math.cos(slope), math.sin(slope)
        half_len = 52
        half_thick = 6
        # Coordinates of the surfboard's tail and nose, adjusted for the slope of the wave. The board is drawn as a polygon with a slightly curved shape to simulate a realistic surfboard. A line is drawn down the center of the board to represent a traction pad or design element.
        p_tail = (cx - cos_s * half_len, cy - sin_s * half_len - 2)
        p_nose = (cx + cos_s * half_len, cy + sin_s * half_len - 5)
        board_pts = [
            (p_tail[0] - sin_s * half_thick, p_tail[1] + cos_s * half_thick),
            (p_nose[0] - sin_s * (half_thick * 0.6), p_nose[1] + cos_s * (half_thick * 0.6)),
            (p_nose[0] + sin_s * (half_thick * 0.6), p_nose[1] - cos_s * (half_thick * 0.6)),
            (p_tail[0] + sin_s * half_thick, p_tail[1] - cos_s * half_thick),
        ]
        pygame.draw.polygon(surf, (255, 190, 11), board_pts)
        pygame.draw.polygon(surf, (215, 130, 0), board_pts, 2)
        # Pasek na środku deski
        pygame.draw.line(
            surf,
            (230, 57, 70),
            (cx - cos_s * 18, cy - sin_s * 18 - 3),
            (cx + cos_s * 18, cy + sin_s * 18 - 4),
            3,
        )

        # 5. Surfer and his body parts, calculated based on the pendulum's angle and position on the surfboard. The surfer's legs, torso, arms, and head are drawn using lines and circles to represent the body parts. The arms are spread out for balance, and the head is drawn with a skin tone color. The surfer's position is adjusted based on the wave's effect on the surfboard.
        th, _ = self.state
        foot_x, foot_y = cx, cy - 5
        hip_x = foot_x + math.sin(th * 0.85) * 48
        hip_y = foot_y - math.cos(th * 0.85) * 48
        shoulder_x = hip_x + math.sin(th) * 52
        shoulder_y = hip_y - math.cos(th) * 52
        head_x = shoulder_x + math.sin(th) * 20
        head_y = shoulder_y - math.cos(th) * 20

        #legs
        pygame.draw.line(surf, (29, 53, 87), (foot_x, foot_y), (hip_x, hip_y), 10)
        # Tułów (koszulka)
        pygame.draw.line(surf, (230, 57, 70), (hip_x, hip_y), (shoulder_x, shoulder_y), 12)

        #hands (arms) with a spread angle for balance, drawn as lines extending from the shoulders. The hands are represented as small circles at the end of the arms. The position of the arms is calculated based on the pendulum's angle to simulate a realistic surfing stance.
        arm_spread = 34
        left_hand = (
            shoulder_x - math.cos(th) * arm_spread,
            shoulder_y - math.sin(th) * arm_spread + 8,
        )
        right_hand = (
            shoulder_x + math.cos(th) * arm_spread,
            shoulder_y + math.sin(th) * arm_spread + 8,
        )
        pygame.draw.line(surf, (230, 57, 70), (shoulder_x, shoulder_y), left_hand, 6)
        pygame.draw.line(surf, (230, 57, 70), (shoulder_x, shoulder_y), right_hand, 6)
        pygame.draw.circle(surf, (255, 205, 160), (int(left_hand[0]), int(left_hand[1])), 5)
        pygame.draw.circle(surf, (255, 205, 160), (int(right_hand[0]), int(right_hand[1])), 5)

        # head (skin tone) with a circle representing the head, drawn at the end of the neck. The head is positioned based on the pendulum's angle to simulate the surfer looking forward while maintaining balance on the surfboard.
        pygame.draw.circle(surf, (255, 205, 160), (int(head_x), int(head_y)), 12)
        pygame.draw.circle(surf, (180, 120, 80), (int(head_x), int(head_y)), 12, 2)

        # 6. HUD (Heads-Up Display) with angle, step count, and status. The HUD is drawn as a semi-transparent rectangle in the top-left corner of the screen. It displays the current angle of the pendulum in degrees, the number of steps taken out of the maximum allowed steps, and the status indicating whether the surfer is balanced or has fallen. The text color changes based on the status to provide visual feedback to the user.
        font = pygame.font.SysFont("arial", 16, bold=True)
        hud_bg = pygame.Surface((195, 72), pygame.SRCALPHA)
        pygame.draw.rect(hud_bg, (15, 23, 42, 155), (0, 0, 195, 72), border_radius=8)
        surf.blit(hud_bg, (12, 12))

        angle_deg = math.degrees(th)
        status = "UPADEK!" if abs(th) > math.pi / 2 else "BALANS"
        status_col = (255, 107, 107) if status == "UPADEK!" else (134, 239, 172)

        surf.blit(font.render(f"Kat: {angle_deg:+.1f} deg", True, (248, 250, 252)), (22, 18))
        surf.blit(font.render(f"Krok: {self.step_count}/{self.max_steps}", True, (248, 250, 252)), (22, 38))
        surf.blit(font.render(f"Status: {status}", True, status_col), (22, 56))

        self.screen.blit(surf, (0, 0))

        if self.render_mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()
            return None
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )
#closes the Pygame window and cleans up resources when the environment is no longer needed. It checks if the screen is initialized, and if so, it quits the Pygame display and the Pygame library itself, setting the screen to None to indicate that rendering is no longer active.
    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.screen = None
