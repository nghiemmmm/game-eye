import logging

log = logging.getLogger(__name__)

class BlinkActions:
    """
    Parses Eye Aspect Ratio (EAR) values frame-by-frame to identify
    intentional dual-eye blinks and single-eye winks, mapping them to 
    discrete click and command events.
    """
    def __init__(self, blink_threshold=0.18, wink_threshold=0.18, min_frames=2, max_frames=12):
        """
        :param blink_threshold: Threshold below which eyes are considered closed
        :param wink_threshold: Threshold below which a single eye is considered closed
        :param min_frames: Minimum consecutive frames for a valid intent blink
        :param max_frames: Maximum consecutive frames for a valid intent blink (prevents natural long blinks)
        """
        self.blink_threshold = blink_threshold
        self.wink_threshold = wink_threshold
        self.min_frames = min_frames
        self.max_frames = max_frames
        
        self.blink_frames = 0
        self.wink_l_frames = 0
        self.wink_r_frames = 0
        self.cooldown = 0

    def update(self, ear_left, ear_right):
        """
        Evaluates EAR values for one frame.
        
        :param ear_left: EAR of the left eye
        :param ear_right: EAR of the right eye
        :return: String event ('blink', 'wink_left', 'wink_right') or None
        """
        if self.cooldown > 0:
            self.cooldown -= 1

        ear_avg = (ear_left + ear_right) / 2.0
        event = None

        # Check conditions
        is_blink = ear_avg < self.blink_threshold
        is_wink_l = ear_left < self.wink_threshold and ear_right > (self.wink_threshold * 1.5)
        is_wink_r = ear_right < self.wink_threshold and ear_left > (self.wink_threshold * 1.5)

        if is_blink:
            self.blink_frames += 1
            self.wink_l_frames = 0
            self.wink_r_frames = 0
        elif is_wink_l:
            self.wink_l_frames += 1
            self.blink_frames = 0
            self.wink_r_frames = 0
        elif is_wink_r:
            self.wink_r_frames += 1
            self.blink_frames = 0
            self.wink_l_frames = 0
        else:
            # Transition from active to inactive: evaluate duration
            if self.cooldown == 0:
                if self.min_frames <= self.blink_frames <= self.max_frames:
                    event = 'blink'
                    self.cooldown = 12
                elif self.min_frames <= self.wink_l_frames <= self.max_frames:
                    event = 'wink_left'
                    self.cooldown = 12
                elif self.min_frames <= self.wink_r_frames <= self.max_frames:
                    event = 'wink_right'
                    self.cooldown = 12

            # Reset counts
            self.blink_frames = 0
            self.wink_l_frames = 0
            self.wink_r_frames = 0

        return event

    def reset(self):
        """Resets the state of the blink action detector."""
        self.blink_frames = 0
        self.wink_l_frames = 0
        self.wink_r_frames = 0
        self.cooldown = 0
