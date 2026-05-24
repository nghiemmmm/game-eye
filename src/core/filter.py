import numpy as np

class AdaptiveEMAFilter:
    """
    Adaptive Exponential Moving Average filter.
    Dynamically adjusts the smoothing factor (alpha) based on the speed/distance of motion.
    When movement is large (saccade), alpha increases to reduce latency.
    When movement is small (fixation), alpha decreases to eliminate jitter and noise.
    """
    def __init__(self, alpha_min=0.1, alpha_max=0.8, sensitivity=0.005):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.sensitivity = sensitivity
        
        self.smoothed_x = None
        self.smoothed_y = None

    def filter(self, x, y):
        """
        Applies adaptive EMA filtering on raw (x, y) coordinates.
        
        :param x: raw x-coordinate
        :param y: raw y-coordinate
        :return: (smoothed_x, smoothed_y)
        """
        if self.smoothed_x is None or self.smoothed_y is None:
            self.smoothed_x = x
            self.smoothed_y = y
            return x, y

        # Calculate distance from last smoothed point
        dist_x = abs(x - self.smoothed_x)
        dist_y = abs(y - self.smoothed_y)

        # Compute adaptive alpha values
        alpha_x = np.clip(self.alpha_min + self.sensitivity * dist_x, self.alpha_min, self.alpha_max)
        alpha_y = np.clip(self.alpha_min + self.sensitivity * dist_y, self.alpha_min, self.alpha_max)

        # Apply EMA formula
        self.smoothed_x = alpha_x * x + (1.0 - alpha_x) * self.smoothed_x
        self.smoothed_y = alpha_y * y + (1.0 - alpha_y) * self.smoothed_y

        return int(round(self.smoothed_x)), int(round(self.smoothed_y))

    def reset(self):
        """
        Resets the filter state.
        """
        self.smoothed_x = None
        self.smoothed_y = None
