import cv2
import numpy as np
import logging

log = logging.getLogger(__name__)

class CalibrationManager:
    """
    Manages the 5-point calibration procedure using a fullscreen OpenCV window.
    Captures eye/head features for Top-Left, Top-Right, Bottom-Left, Bottom-Right, and Center.
    """
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height

        # Define 5 calibration target coordinates with safety margins
        margin_x = int(screen_width * 0.08)
        margin_y = int(screen_height * 0.08)
        cx = screen_width // 2
        cy = screen_height // 2

        self.calibration_points = [
            (margin_x, margin_y),                         # 1. Top-Left
            (screen_width - margin_x, margin_y),          # 2. Top-Right
            (margin_x, screen_height - margin_y),          # 3. Bottom-Left
            (screen_width - margin_x, screen_height - margin_y), # 4. Bottom-Right
            (cx, cy)                                      # 5. Center
        ]
        self.point_names = ["Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right", "Center"]
        self.current_point_idx = 0
        self.collected_data = []
        self.is_active = False

    def start(self):
        """Starts the calibration procedure."""
        self.current_point_idx = 0
        self.collected_data = []
        self.is_active = True
        log.info("Interactive Calibration procedure started.")

    def get_current_target(self):
        """Returns the screen coordinate of the current calibration target."""
        if not self.is_active or self.current_point_idx >= len(self.calibration_points):
            return None
        return self.calibration_points[self.current_point_idx]

    def record_point(self, feature_vector):
        """
        Associates the given feature vector with the current target coordinate.
        Advances to the next calibration point.
        """
        if not self.is_active or feature_vector is None:
            return False

        target_pos = self.calibration_points[self.current_point_idx]
        self.collected_data.append({
            'feature_vector': feature_vector,
            'screen_pos': target_pos
        })
        log.info(f"Recorded feature vector for point {self.point_names[self.current_point_idx]} ({target_pos})")
        
        self.current_point_idx += 1
        if self.current_point_idx >= len(self.calibration_points):
            self.is_active = False
            log.info("Collected all calibration points.")
            return True # Calibration points collection finished
        return False

    def draw_calibration_screen(self):
        """
        Renders a premium fullscreen calibration HUD with smooth circles and instructions.
        """
        # Create dark background canvas
        canvas = np.zeros((self.screen_height, self.screen_width, 3), dtype=np.uint8)
        # Add subtle cyber grid pattern for aesthetics
        for y in range(0, self.screen_height, 60):
            cv2.line(canvas, (0, y), (self.screen_width, y), (15, 10, 5), 1)
        for x in range(0, self.screen_width, 60):
            cv2.line(canvas, (x, 0), (x, self.screen_height), (15, 10, 5), 1)

        if not self.is_active:
            return canvas

        # Get current calibration target position
        tx, ty = self.calibration_points[self.current_point_idx]

        # Draw glowing animated outer ring
        cv2.circle(canvas, (tx, ty), 32, (0, 0, 180), 2, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 24, (0, 165, 255), 2, lineType=cv2.LINE_AA)
        # Draw solid inner core
        cv2.circle(canvas, (tx, ty), 8, (0, 0, 255), -1, lineType=cv2.LINE_AA)

        # Draw beautiful overlay UI instructions
        font = cv2.FONT_HERSHEY_DUPLEX
        text1 = "CALIBRATION MODE"
        text2 = f"Look at the glowing RED dot and press SPACE to capture"
        text3 = f"Point {self.current_point_idx + 1}/5: {self.point_names[self.current_point_idx]}"
        
        # Center aligned instructions
        cv2.putText(canvas, text1, (self.screen_width // 2 - 150, 80), font, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, text2, (self.screen_width // 2 - 350, self.screen_height - 100), font, 0.75, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, text3, (self.screen_width // 2 - 130, self.screen_height - 60), font, 0.70, (0, 255, 100), 1, cv2.LINE_AA)

        return canvas
