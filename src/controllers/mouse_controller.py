import pyautogui
import logging

log = logging.getLogger(__name__)

# Enable PyAutoGUI fail-safe: moving mouse to any corner will abort execution
pyautogui.FAILSAFE = True
# Disable default delay to ensure instantaneous real-time movement
pyautogui.PAUSE = 0.0

class MouseController:
    """
    Controls screen mouse pointer coordinates and trigger clicks.
    Optimized for high-frequency real-time execution.
    """
    def __init__(self):
        self.screen_width, self.screen_height = pyautogui.size()
        log.info(f"MouseController initialized. Target Screen: {self.screen_width}x{self.screen_height}")

    def move(self, x, y):
        """
        Moves the mouse pointer instantaneously to absolute coordinates (x, y).
        
        :param x: Target X coordinate
        :param y: Target Y coordinate
        """
        try:
            # Clamp coordinates to screen boundaries to prevent out-of-bounds movement
            cx = int(max(0, min(self.screen_width - 1, x)))
            cy = int(max(0, min(self.screen_height - 1, y)))
            
            # _pause=False prevents pyautogui's built-in sleep (which defaults to 0.1s!)
            pyautogui.moveTo(cx, cy, duration=0.0, _pause=False)
        except Exception as e:
            log.error(f"Failed to move mouse to ({x}, {y}): {e}")

    def click(self, button='left'):
        """
        Performs a click event.
        
        :param button: 'left' or 'right'
        """
        try:
            pyautogui.click(button=button, _pause=False)
            log.info(f"Mouse Click triggered: {button.upper()}")
        except Exception as e:
            log.error(f"Failed to click mouse: {e}")
            
    def get_screen_size(self):
        """Returns screen width and height."""
        return self.screen_width, self.screen_height
