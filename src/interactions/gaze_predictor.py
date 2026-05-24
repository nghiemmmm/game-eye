import time
import numpy as np

class GazePredictor:
    """
    Predicts short-term gaze trajectory vectors using rolling history velocity/acceleration trends
    to actively compensate for network stream, display, or thread-decoupling latency.
    """
    def __init__(self, history_len=5, lookahead_frames=1.5):
        """
        :param history_len: The number of coordinates to track for trend calculations
        :param lookahead_frames: The factor of frames to predict forward (usually 1.0 to 2.0)
        """
        self.history_len = history_len
        self.lookahead = lookahead_frames
        self.history = []  # List of tuples (x, y, timestamp)

    def update(self, x, y):
        """
        Appends gaze coordinate and predicts future screen coordinates.
        
        :param x: Current filtered X coordinate
        :param y: Current filtered Y coordinate
        :return: (predicted_x, predicted_y)
        """
        now = time.time()
        self.history.append((x, y, now))
        
        if len(self.history) > self.history_len:
            self.history.pop(0)

        if len(self.history) < 3:
            return x, y

        # Calculate average velocity (pixels per second) over history
        vels_x = []
        vels_y = []
        dts = []

        for i in range(1, len(self.history)):
            p1, p2 = self.history[i-1], self.history[i]
            dt = p2[2] - p1[2]
            if dt > 0:
                vels_x.append((p2[0] - p1[0]) / dt)
                vels_y.append((p2[1] - p1[1]) / dt)
                dts.append(dt)

        if not dts:
            return x, y

        avg_vel_x = sum(vels_x) / len(vels_x)
        avg_vel_y = sum(vels_y) / len(vels_y)
        avg_dt = sum(dts) / len(dts)

        # Extrapolate position: pos_new = pos + velocity * dt * lookahead
        pred_x = x + avg_vel_x * avg_dt * self.lookahead
        pred_y = y + avg_vel_y * avg_dt * self.lookahead

        return int(round(pred_x)), int(round(pred_y))

    def reset(self):
        """Resets the gaze predictor history."""
        self.history = []
