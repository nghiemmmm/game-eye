import time
import math

class FixationLock:
    """
    Temporarily locks the cursor to a stable centroid when a fixation is detected, 
    completely eliminating micro-tremors during hover actions (like button focus).
    Automatically breaks the lock when an intentional large gaze shift (saccade) occurs.
    """
    def __init__(self, dispersion_pixels=40, lock_time_ms=400, break_threshold_pixels=100):
        """
        :param dispersion_pixels: Max bounding diameter to trigger fixation
        :param lock_time_ms: Dwell duration in milliseconds to lock
        :param break_threshold_pixels: Movement step distance to break the lock
        """
        self.dispersion = dispersion_pixels
        self.lock_time_s = lock_time_ms / 1000.0
        self.break_threshold = break_threshold_pixels

        self.history = []  # sliding window history: (x, y, timestamp)
        self.lock_centroid = None  # (cx, cy) when locked
        self.lock_start_time = None
        self.is_locked = False

    def process(self, x, y):
        """
        Processes new coordinate and evaluates the lock state.
        
        :param x: Target X coordinate
        :param y: Target Y coordinate
        :return: (locked_x, locked_y, is_locked)
        """
        now = time.time()

        # If already locked, check break condition
        if self.is_locked and self.lock_centroid is not None:
            dist = math.sqrt((x - self.lock_centroid[0])**2 + (y - self.lock_centroid[1])**2)
            if dist > self.break_threshold:
                # Intentional saccade detected; break lock immediately
                self.is_locked = False
                self.lock_centroid = None
                self.lock_start_time = None
                self.history = []
            else:
                # Return locked coordinate
                return self.lock_centroid[0], self.lock_centroid[1], True

        # Append to sliding history window
        self.history.append((x, y, now))
        self.history = [pt for pt in self.history if now - pt[2] <= self.lock_time_s]

        if len(self.history) < 2:
            return x, y, False

        xs = [pt[0] for pt in self.history]
        ys = [pt[1] for pt in self.history]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        disp = math.sqrt((max_x - min_x)**2 + (max_y - min_y)**2)

        if disp <= self.dispersion:
            if self.lock_start_time is None:
                self.lock_start_time = self.history[0][2]
            
            duration = now - self.lock_start_time
            if duration >= self.lock_time_s:
                self.is_locked = True
                self.lock_centroid = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
                return self.lock_centroid[0], self.lock_centroid[1], True
        else:
            self.lock_start_time = None

        return x, y, False

    def reset(self):
        """Resets the fixation lock state."""
        self.history = []
        self.lock_centroid = None
        self.lock_start_time = None
        self.is_locked = False
