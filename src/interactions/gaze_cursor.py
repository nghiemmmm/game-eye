import logging
import math
import numpy as np

from core.filter import AdaptiveEMAFilter
from core.one_euro_filter import OneEuroFilter2D
from interactions.deadzone_filter import DeadZoneFilter
from interactions.velocity_filter import VelocityFilter
from interactions.fixation_lock import FixationLock
from interactions.gaze_predictor import GazePredictor

log = logging.getLogger(__name__)

class GazeCursor:
    """
    Highly advanced Gaze-to-Cursor control engine.
    Wires a multi-stage stabilization pipeline:
    Raw Gaze -> Core Filter (EMA/OneEuro) -> Dead Zone -> Fixation Lock -> Velocity Clamp -> Analog Joystick -> Gaze Predictor.
    """
    def __init__(self, screen_width, screen_height, smoothing_filter=None):
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # 1. Multi-Stage Pipeline Components
        self.active_filter = 'one_euro'  # 'one_euro' or 'ema'
        self.ema = smoothing_filter or AdaptiveEMAFilter(alpha_min=0.03, alpha_max=0.35, sensitivity=0.003)
        self.one_euro = OneEuroFilter2D(mincutoff=0.6, beta=0.02, dcutoff=1.0)
        
        self.dead_zone = DeadZoneFilter(radius_threshold=18)
        self.fixation_lock = FixationLock(dispersion_pixels=40, lock_time_ms=450, break_threshold_pixels=90)
        self.velocity_filter = VelocityFilter(max_step_pixels=45)
        self.predictor = GazePredictor(history_len=6, lookahead_frames=1.2)

        # Movement Mapping Mode: 'absolute' (standard) or 'relative' (analog joystick)
        self.control_mode = 'absolute'
        self.relative_speed = 3.5  # Relative motion velocity speed multiplier
        self.relative_deadzone = 120  # Pixels away from screen center to trigger motion
        
        # State variables
        self.raw_x = screen_width // 2
        self.raw_y = screen_height // 2
        self.smooth_x = self.raw_x
        self.smooth_y = self.raw_y
        
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.is_locked = False

    def update(self, rx, ry, smoothing_scale=1.0):
        """
        Processes raw gaze through the multi-stage stabilization pipeline.
        
        :param rx: Raw estimated X coordinate
        :param ry: Raw estimated Y coordinate
        :param smoothing_scale: Scaling factor (0.0 to 1.0) to ramp up tracking responsiveness
        :return: (stabilized_x, stabilized_y)
        """
        self.raw_x = rx
        self.raw_y = ry

        # Stage 1: Core Filtering (EMA vs One Euro)
        if self.active_filter == 'one_euro':
            fx, fy = self.one_euro.filter(rx, ry)
        else:
            fx, fy = self.ema.filter(rx, ry)

        # Stage 2: Dead Zone tremor suppression
        fx, fy = self.dead_zone.filter(fx, fy)

        # Stage 3: Fixation Latching
        fx, fy, self.is_locked = self.fixation_lock.process(fx, fy)

        # Stage 4: Velocity Clamping (prevent teleporting jumps)
        fx, fy = self.velocity_filter.filter(fx, fy)

        # Stage 5: Coordinate Movement Mapping
        prev_smooth_x = self.smooth_x
        prev_smooth_y = self.smooth_y

        if self.control_mode == 'relative':
            # Analog Joystick mode: Gaze displacement relative to center steers cursor
            cx = self.screen_width // 2
            cy = self.screen_height // 2
            dx = fx - cx
            dy = fy - cy
            dist = math.sqrt(dx**2 + dy**2)

            if dist > self.relative_deadzone:
                # Calculate steer scaling with exponent 1.4 for exponential analog control feel
                steer_scale = (dist - self.relative_deadzone) / (self.screen_width * 0.5)
                scaled_speed = self.relative_speed * (steer_scale ** 1.4) * smoothing_scale
                
                # Update coordinate relative velocity step
                self.smooth_x = int(round(self.smooth_x + scaled_speed * (dx / dist) * 100))
                self.smooth_y = int(round(self.smooth_y + scaled_speed * (dy / dist) * 100))
        else:
            # Absolute Mapping mode: smooth glide interpolation scale
            alpha = 0.28 * smoothing_scale
            self.smooth_x = int(round(self.smooth_x + alpha * (fx - self.smooth_x)))
            self.smooth_y = int(round(self.smooth_y + alpha * (fy - self.smooth_y)))

        # Keep clamped to screen dimensions
        self.smooth_x = max(0, min(self.screen_width - 1, self.smooth_x))
        self.smooth_y = max(0, min(self.screen_height - 1, self.smooth_y))

        # Compute velocity vectors for stats
        self.velocity_x = (self.smooth_x - prev_smooth_x) * 30.0  # Approx pixels per second (at 30 FPS)
        self.velocity_y = (self.smooth_y - prev_smooth_y) * 30.0

        # Stage 6: Latency-compensation Predictor
        px, py = self.predictor.update(self.smooth_x, self.smooth_y)
        
        # Clamp predictor values
        px = max(0, min(self.screen_width - 1, px))
        py = max(0, min(self.screen_height - 1, py))

        return px, py

    def get_position(self):
        """Returns the current smoothed coordinates."""
        return self.smooth_x, self.smooth_y


    def reset(self):
        """Resets all sub-filters in the pipeline."""
        self.ema.reset()
        self.one_euro.reset()
        self.dead_zone.reset()
        self.velocity_filter.reset()
        self.fixation_lock.reset()
        self.predictor.reset()
        
        self.smooth_x = self.screen_width // 2
        self.smooth_y = self.screen_height // 2
        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.is_locked = False
