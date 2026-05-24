import math

class VelocityFilter:
    """
    Prevents sudden large cursor jumps and acceleration spikes.
    Clamps the maximum movement step size between consecutive frames,
    ensuring fluid, inertial, and physically stable cursor transitions.
    """
    def __init__(self, max_step_pixels=40):
        """
        :param max_step_pixels: Maximum allowed displacement per frame in pixels
        """
        self.max_step = max_step_pixels
        self.last_x = None
        self.last_y = None

    def filter(self, x, y):
        """
        Filters raw inputs by capping maximum step size.
        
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

        if dist > self.max_step:
            # Velocity exceeds clamp threshold, scale the step vector back
            scale = self.max_step / dist
            self.last_x = int(round(self.last_x + dx * scale))
            self.last_y = int(round(self.last_y + dy * scale))
        else:
            self.last_x = x
            self.last_y = y

        return self.last_x, self.last_y

    def reset(self):
        """Resets the velocity filter history."""
        self.last_x = None
        self.last_y = None
