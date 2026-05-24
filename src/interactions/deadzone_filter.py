import math

class DeadZoneFilter:
    """
    Filters out involuntary micro-tremors and eye micro-saccades.
    Freezes coordinates if they stay within a tiny threshold circle, 
    and applies a sliding interpolation to prevent cursor jump transitions on exit.
    """
    def __init__(self, radius_threshold=15):
        """
        :param radius_threshold: Bounding radius in pixels to ignore movements
        """
        self.radius_threshold = radius_threshold
        self.last_x = None
        self.last_y = None

    def filter(self, x, y):
        """
        Filters raw inputs using a sliding dead zone.
        
        :param x: Target X coordinate
        :param y: Target Y coordinate
        :return: (filtered_x, filtered_y)
        """
        if self.last_x is None or self.last_y is None:
            self.last_x = x
            self.last_y = y
            return x, y

        dx = x - self.last_x
        dy = y - self.last_y
        dist = math.sqrt(dx**2 + dy**2)

        if dist < self.radius_threshold:
            # Gaze remains inside the dead zone; freeze cursor at last position
            return self.last_x, self.last_y
        else:
            # Intentional movement outside dead zone.
            # Apply smooth sliding offset so the cursor doesn't teleport
            slide_scale = (dist - self.radius_threshold) / dist
            self.last_x = int(round(self.last_x + dx * slide_scale))
            self.last_y = int(round(self.last_y + dy * slide_scale))
            return self.last_x, self.last_y

    def reset(self):
        """Resets the dead zone filter history."""
        self.last_x = None
        self.last_y = None
