import cv2
import numpy as np

class GazeDebugOverlay:
    """
    Renders high-fidelity graphical overlays directly on the local OpenCV frame 
    for visual analysis of raw gaze inputs, filtered outputs, dead zone radii, 
    velocity vectors, and fixation locking states.
    """
    def __init__(self):
        pass

    def draw(self, frame, raw_x, raw_y, filtered_x, filtered_y, deadzone_radius, 
             is_locked, velocity_x, velocity_y, active_filter_name):
        """
        Overlays graphical debug shapes and lines on the frame.
        
        :param frame: input frame image
        :param raw_x: raw gaze X projected onto frame size
        :param raw_y: raw gaze Y projected onto frame size
        :param filtered_x: filtered gaze X projected onto frame size
        :param filtered_y: filtered gaze Y projected onto frame size
        :param deadzone_radius: dead zone radius mapped to frame scale
        :param is_locked: Boolean fixation lock indicator
        :param velocity_x: Velocity vector X component
        :param velocity_y: Velocity vector Y component
        :param active_filter_name: 'OneEuro' or 'EMA'
        :return: annotated frame
        """
        if frame is None:
            return None

        annotated = frame.copy()
        h, w, _ = annotated.shape

        # Mappings: screen-size coords to frame-size local coordinates
        # Screen dimensions default: 1920x1080
        rx = int((raw_x / 1920) * w)
        ry = int((raw_y / 1080) * h)
        fx = int((filtered_x / 1920) * w)
        fy = int((filtered_y / 1080) * h)
        dr = int((deadzone_radius / 1920) * w)

        # 1. Draw Raw Gaze point (Cyan circle with crosshair)
        cv2.circle(annotated, (rx, ry), 6, (255, 255, 0), 1, lineType=cv2.LINE_AA)
        cv2.line(annotated, (rx - 10, ry), (rx + 10, ry), (255, 255, 0), 1)
        cv2.line(annotated, (rx, ry - 10), (rx, ry + 10), (255, 255, 0), 1)

        # 2. Draw Dead Zone Radius circle around filtered center (Yellow dotted/solid)
        deadzone_color = (0, 200, 255) if is_locked else (100, 100, 100)
        cv2.circle(annotated, (fx, fy), max(2, dr), deadzone_color, 1, lineType=cv2.LINE_AA)

        # 3. Draw Filtered Gaze point (Bright neon Green solid circle)
        cv2.circle(annotated, (fx, fy), 8, (0, 255, 100), -1, lineType=cv2.LINE_AA)
        cv2.circle(annotated, (fx, fy), 10, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # 4. Draw Velocity Vector arrow (Red arrow from filtered target)
        vx = int(velocity_x * 0.5)
        vy = int(velocity_y * 0.5)
        if abs(vx) > 1 or abs(vy) > 1:
            cv2.arrowedLine(annotated, (fx, fy), (fx + vx, fy + vy), (0, 0, 255), 2, tipLength=0.3)

        # 5. Draw Debug Info Box
        cv2.rectangle(annotated, (w - 290, 10), (w - 10, 170), (20, 15, 10), -1)
        cv2.rectangle(annotated, (w - 290, 10), (w - 10, 170), (0, 255, 255), 1)

        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(annotated, "STABILIZATION DEBUG", (w - 275, 30), font, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        
        lock_status = "LOCKED" if is_locked else "FREE"
        lock_color = (0, 255, 100) if is_locked else (200, 200, 200)
        cv2.putText(annotated, f"Lock State: {lock_status}", (w - 275, 55), font, 0.45, lock_color, 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Filter: {active_filter_name}", (w - 275, 75), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Raw X/Y: {raw_x}, {raw_y}", (w - 275, 95), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"Filtered X/Y: {filtered_x}, {filtered_y}", (w - 275, 115), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        
        speed = math.sqrt(velocity_x**2 + velocity_y**2)
        cv2.putText(annotated, f"Speed: {speed:.1f} px/sec", (w - 275, 135), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.shadowBlur = 0

        return annotated
