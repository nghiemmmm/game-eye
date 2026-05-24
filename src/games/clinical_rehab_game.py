import math
import time
import random
import numpy as np
import logging

log = logging.getLogger(__name__)

class ClinicalRehabGame:
    """
    Master Clinical Rehabilitation Game Engine.
    Simulates 4 distinct clinical eye exercise profiles:
    - Corner-to-Center: Eased diagonal trajectories with transverse sine wave oscillations and fixation holds.
    - Rainbow Tracking: Parabolic smooth pursuit along the lower visual field.
    - Bouncing Floor Ball: Physical gravity, velocities, boundary wall flips, and floor bounces.
    - Spiral Tracking: Archimedean circular rotational winding in and out.
    """
    def __init__(self, screen_width, screen_height):
        self.width = screen_width
        self.height = screen_height
        
        # Configuration parameters (slid dynamically from frontend)
        self.active_mode = 'corner_to_center'  # 'corner_to_center', 'rainbow', 'bouncing_ball', 'spiral'
        self.speed = 1.0
        self.size = 20.0
        self.complexity = 'normal'  # 'easy', 'normal', 'hard'

        # Target coordinates
        self.target_x = screen_width // 2
        self.target_y = screen_height // 2
        self.angle = 0.0
        self.prev_time = time.time()

        # Corner-to-Center specific variables
        self.corner_idx = 0
        self.corner_t = 0.0
        self.corner_holding = False
        self.corner_hold_start = 0.0
        self.corners = [
            (int(screen_width * 0.08), int(screen_height * 0.08)),  # Top-Left
            (int(screen_width * 0.92), int(screen_height * 0.08)),  # Top-Right
            (int(screen_width * 0.08), int(screen_height * 0.92)),  # Bottom-Left
            (int(screen_width * 0.92), int(screen_height * 0.92))   # Bottom-Right
        ]

        # Rainbow specific variables
        self.rainbow_t = 0.0
        self.rainbow_direction = 1.0  # 1.0 for forward, -1.0 for reverse

        # Bouncing ball specific variables
        self.ball_x = screen_width // 2
        self.ball_y = screen_height // 2
        self.ball_vx = 350.0  # Pixels per second
        self.ball_vy = -200.0
        self.gravity = 400.0  # Gravity acceleration pixels/sec^2
        self.restitution = 0.85  # Bounce bounciness multiplier

        # Spiral specific variables
        self.spiral_theta = 0.0
        self.spiral_direction = 1.0  # 1.0 for winding out, -1.0 for winding in

        # Performance analytics & scoring
        self.score = 0
        self.combo = 0
        self.multiplier = 1.0
        self.accuracy_sum = 0.0
        self.updates_count = 0
        self.gaze_history = []
        self.target_history = []
        self.smoothness_history = []

    def select_mode(self, mode):
        """Switches exercise profiles and resets internal coordinates."""
        if mode not in ['corner_to_center', 'rainbow', 'bouncing_ball', 'spiral']:
            log.error(f"Invalid rehab mode requested: {mode}")
            return
        if self.active_mode == mode:
            return
            
        log.info(f"Clinical rehab mode switching: {self.active_mode} -> {mode}")
        self.active_mode = mode
        self.reset_coordinates()

    def reset_coordinates(self):
        """Resets target coordinates based on active profile."""
        cx = self.width // 2
        cy = self.height // 2
        
        self.target_x = cx
        self.target_y = cy
        self.angle = 0.0
        self.prev_time = time.time()
        
        self.corner_t = 0.0
        self.corner_holding = False
        self.corner_idx = random.randint(0, 3)
        
        self.rainbow_t = 0.0
        self.rainbow_direction = 1.0
        
        self.ball_x = cx
        self.ball_y = cy
        self.ball_vx = 300.0 * (1.0 if random.random() > 0.5 else -1.0)
        self.ball_vy = -150.0
        
        self.spiral_theta = 0.0
        self.spiral_direction = 1.0

    def update_target(self):
        """Simulates coordinates frame-by-frame based on active math model."""
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now

        # Limit delta time to prevent physics anomalies on CPU lag spikes
        dt = min(0.06, dt)

        cx = self.width / 2.0
        cy = self.height / 2.0

        if self.active_mode == 'corner_to_center':
            # Easing diagonal trajectory towards center
            start_x, start_y = self.corners[self.corner_idx]
            
            if self.corner_holding:
                # Hold target completely still at center to train fixation stability
                self.target_x = int(cx)
                self.target_y = int(cy)
                
                if now - self.corner_hold_start >= 0.8: # Hold for 800ms
                    # Finished holding, pick a new random corner and restart glide
                    self.corner_holding = False
                    self.corner_t = 0.0
                    
                    prev_idx = self.corner_idx
                    while self.corner_idx == prev_idx:
                        self.corner_idx = random.randint(0, 3)
            else:
                # Calculate cubic eased progress
                # Standard glide duration of 3.5s scaled inversely by speed
                duration = 3.5 / max(0.2, self.speed)
                self.corner_t = min(1.0, self.corner_t + (dt / duration))
                
                t_eased = self.corner_t * self.corner_t * (3.0 - 2.0 * self.corner_t) # Smooth bezier ease-in-out
                
                # Sinusoidal wave offset transverse to direction
                wave_offset = 0.0
                if self.complexity in ['normal', 'hard']:
                    freq = 15.0 if self.complexity == 'hard' else 8.0
                    amp = self.height * (0.06 if self.complexity == 'hard' else 0.03)
                    wave_offset = math.sin(self.corner_t * freq) * amp
                
                # Eased diagonal glide coordinate
                tx = start_x + (cx - start_x) * t_eased
                ty = start_y + (cy - start_y) * t_eased
                
                # Apply transverse wave offsets based on diagonal angles
                if self.corner_idx in [0, 3]:  # TL or BR
                    self.target_x = int(round(tx + wave_offset))
                    self.target_y = int(round(ty - wave_offset))
                else:  # TR or BL
                    self.target_x = int(round(tx + wave_offset))
                    self.target_y = int(round(ty + wave_offset))

                if self.corner_t >= 1.0:
                    # Successfully arrived at center, activate fixation lock hold
                    self.corner_holding = True
                    self.corner_hold_start = now

        elif self.active_mode == 'rainbow':
            # Curved parabolic arc smooth pursuit in the lower visual field
            duration = 4.5 / max(0.2, self.speed)
            
            # Progress tracking (goes 0 to 1, then reverses 1 to 0)
            self.rainbow_t += self.rainbow_direction * (dt / duration)
            if self.rainbow_t >= 1.0:
                self.rainbow_t = 1.0
                self.rainbow_direction = -1.0
            elif self.rainbow_t <= 0.0:
                self.rainbow_t = 0.0
                self.rainbow_direction = 1.0

            # Rainbow width & base height (margin padding)
            rx = self.width * 0.35
            ry = self.height * 0.28
            base_y = self.height * 0.70  # Centered in the lower visual field
            
            # Easingwave option
            wave_y = 0.0
            if self.complexity == 'hard':
                wave_y = math.sin(self.rainbow_t * 30.0) * 15.0
            
            # Parametric coordinates: X traverses linearly, Y describes a sinus curve (rainbow)
            self.target_x = int(round(cx - rx + 2.0 * rx * self.rainbow_t))
            self.target_y = int(round(base_y - ry * math.sin(math.pi * self.rainbow_t) + wave_y))

        elif self.active_mode == 'bouncing_ball':
            # Simulates gravity bouncing sphere
            g_factor = 1.0 if self.complexity != 'easy' else 0.5
            y_base = self.height * 0.85
            
            # Update velocities using gravity acceleration
            self.ball_vy += self.gravity * g_factor * dt * self.speed
            
            # Apply displacement
            self.ball_x += self.ball_vx * dt * self.speed
            self.ball_y += self.ball_vy * dt * self.speed

            margin_x = int(self.width * 0.08)
            floor_y = int(self.height * 0.82)
            ceiling_y = int(self.height * 0.15)

            # Left/Right Wall reflections
            if self.ball_x <= margin_x:
                self.ball_x = margin_x
                self.ball_vx = -self.ball_vx
            elif self.ball_x >= self.width - margin_x:
                self.ball_x = self.width - margin_x
                self.ball_vx = -self.ball_vx

            # Floor elastic rebounds
            if self.ball_y >= floor_y:
                self.ball_y = floor_y
                self.ball_vy = -self.ball_vy * self.restitution
                
                # Restrict tiny micro-rebounds (freeze on floor if energy is gone)
                if abs(self.ball_vy) < 60.0:
                    self.ball_vy = -180.0 - random.random() * 120.0 # Force a fresh pop bounce
            
            # Ceiling bounce
            if self.ball_y <= ceiling_y:
                self.ball_y = ceiling_y
                self.ball_vy = -self.ball_vy * self.restitution

            self.target_x = int(round(self.ball_x))
            self.target_y = int(round(self.ball_y))

        elif self.active_mode == 'spiral':
            # Archimedean Spiral rotation: r = a + b * theta
            # Scale coordinates relative to screen bounds
            max_r = min(self.width, self.height) * 0.38
            
            # Rotation speed and angle increment
            omega = 1.4 * self.speed
            self.spiral_theta += self.spiral_direction * omega * dt
            
            # Wind in and out bounds
            max_theta = 5.5 * math.pi  # ~3.0 rotations
            r_scale = abs(self.spiral_theta) / max_theta
            
            if abs(self.spiral_theta) >= max_theta:
                self.spiral_theta = max_theta * (1.0 if self.spiral_theta > 0 else -1.0)
                self.spiral_direction = -1.0  # start winding back in
            elif abs(self.spiral_theta) <= 0.2:
                self.spiral_theta = 0.2 * (1.0 if self.spiral_theta > 0 else -1.0)
                self.spiral_direction = 1.0   # start winding back out

            r = max_r * r_scale
            
            # Apply wavy orbital offset
            if self.complexity == 'hard':
                r += math.sin(self.spiral_theta * 10.0) * 20.0

            self.target_x = int(round(cx + r * math.cos(self.spiral_theta)))
            self.target_y = int(round(cy + r * math.sin(self.spiral_theta)))

        # Constrain inside boundaries
        self.target_x = max(10, min(self.width - 10, self.target_x))
        self.target_y = max(10, min(self.height - 10, self.target_y))
        
        return self.target_x, self.target_y

    def evaluate_gaze(self, gaze_x, gaze_y):
        """Calculates distance errors, sliding smoothness, and updates scores."""
        now = time.time()
        self.gaze_history.append((gaze_x, gaze_y, now))
        self.target_history.append((self.target_x, self.target_y, now))

        # Keep rolling window to last 4 seconds
        self.gaze_history = [pt for pt in self.gaze_history if now - pt[2] <= 4.0]
        self.target_history = [pt for pt in self.target_history if now - pt[2] <= 4.0]

        # 1. Compute Distance Error
        distance = math.sqrt((gaze_x - self.target_x)**2 + (gaze_y - self.target_y)**2)
        
        # Scale maximum acceptable error (20% of screen width)
        max_err = self.width * 0.20
        accuracy = max(0.0, 1.0 - (distance / max_err))
        
        self.accuracy_sum += accuracy
        self.updates_count += 1
        avg_accuracy = (self.accuracy_sum / self.updates_count) * 100.0

        # Collision Catch check (stardust burst)
        caught = distance < (self.size * 2.2)

        # 2. Combo & Multiplier System
        if accuracy >= 0.76:
            self.combo += 1
            if self.combo % 12 == 0:
                self.multiplier = min(4.0, self.multiplier + 0.5)
            self.score += int(10 * self.multiplier)
        else:
            self.combo = 0
            self.multiplier = 1.0

        # 3. Path Smoothness estimation
        smoothness = 100.0
        if len(self.gaze_history) > 3:
            vels = []
            for i in range(1, len(self.gaze_history)):
                pt1, pt2 = self.gaze_history[i-1], self.gaze_history[i]
                dx = pt2[0] - pt1[0]
                dy = pt2[1] - pt1[1]
                dt = pt2[2] - pt1[2]
                if dt > 0:
                    vels.append(math.sqrt(dx**2 + dy**2) / dt)
            
            if vels:
                std_vel = np.std(vels)
                smoothness = float(max(0.0, min(100.0, 100.0 - std_vel * 0.05)))
        self.smoothness_history.append(smoothness)
        avg_smoothness = sum(self.smoothness_history[-50:]) / max(1, len(self.smoothness_history[-50:]))

        return {
            'target_pos': (self.target_x, self.target_y),
            'distance': distance,
            'caught': caught,
            'accuracy': float(round(accuracy * 100.0, 1)),
            'avg_accuracy': float(round(avg_accuracy, 1)),
            'smoothness': float(round(avg_smoothness, 1)),
            'score': self.score,
            'combo': self.combo,
            'multiplier': float(round(self.multiplier, 1)),
            'active_mode': self.active_mode
        }

    def reset(self):
        """Fully resets all telemetry counters and target coordinates."""
        self.score = 0
        self.combo = 0
        self.multiplier = 1.0
        self.accuracy_sum = 0.0
        self.updates_count = 0
        self.gaze_history.clear()
        self.target_history.clear()
        self.smoothness_history.clear()
        self.reset_coordinates()
