import time
import math

class FixationDetector:
    """
    Implements a dispersion-threshold fixation identification (I-DT) algorithm.
    If the gaze coordinates remain within a specific pixel radius (dispersion) 
    for a minimum duration (dwell time), it flags a fixation event.
    """
    def __init__(self, dispersion_pixels=50, dwell_time_ms=500):
        """
        :param dispersion_pixels: The spatial bounding diameter in pixels
        :param dwell_time_ms: The temporal fixation threshold in milliseconds
        """
        self.dispersion_pixels = dispersion_pixels
        self.dwell_time_s = dwell_time_ms / 1000.0
        
        self.history = []  # Stores sliding window list of (x, y, timestamp)
        self.fixation_start_time = None
        self.is_fixed = False

    def update(self, x, y):
        """
        Adds a new gaze point to the temporal sliding window and evaluates fixation.
        
        :param x: Current gaze X coordinate
        :param y: Current gaze Y coordinate
        :return: (is_fixed, dwell_duration, centroid_x, centroid_y)
        """
        now = time.time()
        self.history.append((x, y, now))
        
        # Prune points outside of the sliding time window
        self.history = [pt for pt in self.history if now - pt[2] <= self.dwell_time_s]
        
        if len(self.history) < 2:
            self.fixation_start_time = None
            self.is_fixed = False
            return False, 0.0, x, y

        xs = [pt[0] for pt in self.history]
        ys = [pt[1] for pt in self.history]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Compute dispersion as bounding box diagonal length
        dispersion = math.sqrt((max_x - min_x)**2 + (max_y - min_y)**2)

        if dispersion <= self.dispersion_pixels:
            if self.fixation_start_time is None:
                self.fixation_start_time = self.history[0][2]
            
            dwell_duration = now - self.fixation_start_time
            centroid_x = int(sum(xs) / len(xs))
            centroid_y = int(sum(ys) / len(ys))
            
            self.is_fixed = dwell_duration >= self.dwell_time_s
            return self.is_fixed, dwell_duration, centroid_x, centroid_y
        else:
            # Dispersion threshold exceeded, reset timer
            self.fixation_start_time = None
            self.is_fixed = False
            return False, 0.0, x, y

    def reset(self):
        """Resets the fixation history."""
        self.history = []
        self.fixation_start_time = None
        self.is_fixed = False
