import logging

log = logging.getLogger(__name__)

class InteractionMode:
    NORMAL_MODE = "NORMAL_MODE"
    EYE_GAME_MODE = "EYE_GAME_MODE"
    CALIBRATION_MODE = "CALIBRATION_MODE"
    DEBUG_MODE = "DEBUG_MODE"

class InteractionModeManager:
    """
    Manages global interactive modes for the platform, enabling/disabling 
    eye-gaze tracking controls, virtual canvas pointers, and coordinate smoothing 
    based on whether a user is in standard menus, calibrating, or inside an active training session.
    """
    def __init__(self, enable_os_mouse=False):
        self.current_mode = InteractionMode.NORMAL_MODE
        self.enable_os_mouse = enable_os_mouse
        
        # Trackers for transition smoothing (fade-in control scale)
        self.smoothing_scale = 1.0
        
    def set_mode(self, mode):
        """Switches interaction mode and triggers logging/state adjustments."""
        if mode not in [InteractionMode.NORMAL_MODE, InteractionMode.EYE_GAME_MODE, InteractionMode.CALIBRATION_MODE, InteractionMode.DEBUG_MODE]:
            log.error(f"Attempted to set invalid interaction mode: {mode}")
            return
            
        if self.current_mode == mode:
            return
            
        log.info(f"Interaction mode transitioning: {self.current_mode} -> {mode}")
        self.current_mode = mode
        
        # Reset transition metrics on switch
        if mode == InteractionMode.EYE_GAME_MODE:
            self.smoothing_scale = 0.05  # Start highly smoothed (very small movements)
        else:
            self.smoothing_scale = 1.0

    def update_transitions(self):
        """Gradually restores coordinate responsiveness to make mode entry buttery-smooth."""
        if self.current_mode == InteractionMode.EYE_GAME_MODE:
            if self.smoothing_scale < 1.0:
                self.smoothing_scale = min(1.0, self.smoothing_scale + 0.05) # Ramps up to full speed in 20 frames

    def process_event(self, event_name):
        """
        Processes frontend game events and updates internal interaction mode states.
        Supported events: GAME_STARTED, GAME_PAUSED, GAME_ENDED, CALIBRATION_STARTED
        """
        if event_name == 'GAME_STARTED':
            self.set_mode(InteractionMode.EYE_GAME_MODE)
        elif event_name == 'GAME_PAUSED':
            log.info("Eye controls temporarily paused.")
        elif event_name == 'GAME_ENDED':
            self.set_mode(InteractionMode.NORMAL_MODE)
        elif event_name == 'CALIBRATION_STARTED':
            self.set_mode(InteractionMode.CALIBRATION_MODE)
        else:
            log.warning(f"Unrecognized frontend event: {event_name}")

    def is_gaze_active(self):
        """Returns True if virtual canvas cursor & eye controls are operational in gameplay/calibration/debug."""
        return self.current_mode in [InteractionMode.EYE_GAME_MODE, InteractionMode.CALIBRATION_MODE, InteractionMode.DEBUG_MODE]

    def is_blink_active(self):
        """Blink clicks and winks should only be processed inside gameplay or calibration."""
        return self.current_mode in [InteractionMode.EYE_GAME_MODE, InteractionMode.CALIBRATION_MODE]
