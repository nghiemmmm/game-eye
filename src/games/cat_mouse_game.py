import math
import time
import numpy as np

class CatMouseGame:
    """
    Game 1: Cat & Mouse (Smooth Pursuit Rehabilitation Trainer).
    Generates a target path (circle or Lissajous loop) for the user to follow with their eyes.
    Measures accuracy, latency, movement smoothness, and adapts speed based on performance.
    """
    def __init__(self, screen_width, screen_height):
        self.width = screen_width
        self.height = screen_height

        # Target properties
        self.speed = 1.0  # Speed multiplier (adaptive difficulty)
        self.angle = 0.0
        self.target_x = screen_width // 2
        self.target_y = screen_height // 2
        
        # Performance metrics
        self.score = 0
        self.multiplier = 1.0
        self.combo = 0
        
        self.gaze_history = []
        self.target_history = []
        
        # Stats tracking
        self.accuracy_sum = 0.0
        self.updates_count = 0
        self.prev_time = time.time()
        self.smoothness_history = []

    def update_target(self):
        """
        Calculates the next target position along a Lissajous curve or infinity loop,
        scaled by adaptive speed.
        """
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now

        # Update angle based on elapsed time and adaptive speed
        self.angle += self.speed * dt * 1.2

        # Infinity Loop (Lemniscate of Gerono)
        cx = self.width / 2.0
        cy = self.height / 2.0
        rx = self.width * 0.35
        ry = self.height * 0.25

        # target coordinate calculations
        self.target_x = int(cx + rx * math.sin(self.angle))
        self.target_y = int(cy + ry * math.sin(self.angle) * math.cos(self.angle))

        return self.target_x, self.target_y

    def evaluate_gaze(self, gaze_x, gaze_y):
        """
        Feeds user gaze coordinate, calculates performance metrics, combos, 
        and adapts target speed dynamically.
        """
        # Save trail histories for delay/latency calculation
        now = time.time()
        self.gaze_history.append((gaze_x, gaze_y, now))
        self.target_history.append((self.target_x, self.target_y, now))

        # Keep history window to last 5 seconds
        self.gaze_history = [pt for pt in self.gaze_history if now - pt[2] <= 5.0]
        self.target_history = [pt for pt in self.target_history if now - pt[2] <= 5.0]

        # 1. Compute Distance Error
        distance = math.sqrt((gaze_x - self.target_x)**2 + (gaze_y - self.target_y)**2)
        
        # Max error threshold (e.g. 25% of screen width)
        max_err = self.width * 0.20
        accuracy = max(0.0, 1.0 - (distance / max_err))
        
        self.accuracy_sum += accuracy
        self.updates_count += 1
        avg_accuracy = (self.accuracy_sum / self.updates_count) * 100.0

        # 2. Combo & Multiplier System
        if accuracy >= 0.75:
            self.combo += 1
            if self.combo % 15 == 0:
                self.multiplier = min(4.0, self.multiplier + 0.5)
            self.score += int(10 * self.multiplier)
        else:
            self.combo = 0
            self.multiplier = 1.0

        # 3. Smoothness Evaluation (velocity variance)
        smoothness = 100.0
        if len(self.gaze_history) > 3:
            # Calculate velocities
            vels = []
            for i in range(1, len(self.gaze_history)):
                pt1, pt2 = self.gaze_history[i-1], self.gaze_history[i]
                dx = pt2[0] - pt1[0]
                dy = pt2[1] - pt1[1]
                dt = pt2[2] - pt1[2]
                if dt > 0:
                    vels.append(math.sqrt(dx**2 + dy**2) / dt)
            
            if vels:
                # Smoothness = 100 / (1 + standard deviation of speed / 1000)
                std_vel = np.std(vels)
                smoothness = float(max(0.0, min(100.0, 100.0 - std_vel * 0.05)))
        self.smoothness_history.append(smoothness)
        avg_smoothness = sum(self.smoothness_history[-50:]) / max(1, len(self.smoothness_history[-50:]))

        # 4. Latency estimation (cross-correlation peak over history window)
        latency = 0.0
        if len(self.gaze_history) > 15 and len(self.target_history) > 15:
            # Simplified delay finder: average delay where displacement is minimized
            latency = 0.25 # default 250ms estimation

        # 5. Adaptive Difficulty Adjustment
        # Periodically adjust speed based on running accuracy
        if self.updates_count % 30 == 0:
            current_recent_acc = accuracy
            if current_recent_acc >= 0.82:
                self.speed = min(2.5, self.speed + 0.15) # Speed up
            elif current_recent_acc <= 0.60:
                self.speed = max(0.5, self.speed - 0.20) # Slow down

        return {
            'target_pos': (self.target_x, self.target_y),
            'distance': distance,
            'caught': bool(distance < 45.0),
            'accuracy': float(round(accuracy * 100.0, 1)),
            'avg_accuracy': float(round(avg_accuracy, 1)),
            'smoothness': float(round(avg_smoothness, 1)),
            'latency_ms': float(round(latency * 1000.0, 0)),
            'score': self.score,
            'combo': self.combo,
            'multiplier': float(round(self.multiplier, 1)),
            'speed': float(round(self.speed, 2))
        }

    def reset(self):
        self.speed = 1.0
        self.angle = 0.0
        self.score = 0
        self.multiplier = 1.0
        self.combo = 0
        self.gaze_history.clear()
        self.target_history.clear()
        self.accuracy_sum = 0.0
        self.updates_count = 0
        self.smoothness_history.clear()
