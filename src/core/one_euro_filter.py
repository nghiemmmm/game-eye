import math
import time

class LowPassFilter:
    """Simple 1D Low Pass Filter."""
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.y = None

    def filter(self, x, alpha=None):
        if alpha is not None:
            self.alpha = alpha
            
        if self.y is None:
            self.y = x
        else:
            self.y = self.alpha * x + (1.0 - self.alpha) * self.y
        return self.y

class OneEuroFilter1D:
    """1D implementation of the One Euro Filter."""
    def __init__(self, mincutoff=0.5, beta=0.004, dcutoff=1.0):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        
        self.x_filt = LowPassFilter()
        self.dx_filt = LowPassFilter()
        self.last_x = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x, dt):
        if self.last_x is None:
            self.last_x = x
            self.x_filt.filter(x, 1.0)
            self.dx_filt.filter(0.0, 1.0)
            return x

        # Calculate raw velocity
        dx = (x - self.last_x) / dt
        self.last_x = x

        # Filter the velocity
        alpha_d = self._alpha(self.dcutoff, dt)
        edx = self.dx_filt.filter(dx, alpha_d)

        # Calculate adaptive cutoff frequency
        cutoff = self.mincutoff + self.beta * abs(edx)

        # Filter the position
        alpha = self._alpha(cutoff, dt)
        return self.x_filt.filter(x, alpha)

class OneEuroFilter2D:
    """
    Advanced 2D One Euro Filter.
    Adapts cutoff frequency based on movement speed:
    - Slowly moving eyes (fixation) get heavy smoothing (cutoff ~ mincutoff) to remove micro-saccade jitters.
    - Rapidly moving eyes (saccade) get light smoothing (cutoff climbs) to ensure zero lag.
    """
    def __init__(self, mincutoff=0.8, beta=0.03, dcutoff=1.0):
        """
        :param mincutoff: Minimum cutoff frequency in Hz (lower = more smoothing at rest)
        :param beta: Speed sensitivity parameter (higher = faster response to saccades)
        :param dcutoff: Cutoff frequency for derivative filtering in Hz
        """
        self.filter_x = OneEuroFilter1D(mincutoff, beta, dcutoff)
        self.filter_y = OneEuroFilter1D(mincutoff, beta, dcutoff)
        self.last_time = None

    def filter(self, x, y):
        """
        Filters raw 2D coordinates. Calculates elapsed time (dt) dynamically.
        
        :param x: Raw X coordinate
        :param y: Raw Y coordinate
        :return: (smoothed_x, smoothed_y)
        """
        now = time.time()
        if self.last_time is None:
            self.last_time = now
            return int(round(x)), int(round(y))

        dt = now - self.last_time
        self.last_time = now
        
        if dt <= 0:
            dt = 1e-4  # Prevent division by zero

        rx = self.filter_x.filter(x, dt)
        ry = self.filter_y.filter(y, dt)

        return int(round(rx)), int(round(ry))

    def reset(self):
        """Resets the internal filter history state."""
        self.filter_x.x_filt.y = None
        self.filter_x.dx_filt.y = None
        self.filter_x.last_x = None
        
        self.filter_y.x_filt.y = None
        self.filter_y.dx_filt.y = None
        self.filter_y.last_x = None
        
        self.last_time = None
