import cv2
import numpy as np

class Visualizer:
    """
    Renders high-fidelity, real-time overlays for face landmarks, iris coordinates, 
    3D head pose axes, and status indicators onto OpenCV video frames.
    """
    def __init__(self):
        # Premium cyber-cyan color scheme
        self.hud_border_color = (255, 200, 0) # Cyan-blue
        self.hud_text_color = (255, 255, 255) # White
        self.hud_success_color = (100, 255, 100) # Green
        self.hud_warning_color = (0, 0, 255) # Red

    def draw(self, frame, landmarks, yaw, pitch, roll, rvec, tvec, features, calibration_active, current_pt_name, fps):
        """
        Renders the entire cyber-hud onto a copy of the frame.
        
        :param frame: input frame
        :param landmarks: face mesh landmarks
        :param yaw: head yaw angle
        :param pitch: head pitch angle
        :param roll: head roll angle
        :param rvec: rotation vector from solvePnP
        :param tvec: translation vector from solvePnP
        :param features: dictionary of eye-tracking features (EAR, ratios)
        :param calibration_active: Boolean indicating if calibration window is active
        :param current_pt_name: Name of current calibration target
        :param fps: current application FPS
        :return: annotated frame copy
        """
        if frame is None:
            return None
            
        draw_frame = frame.copy()
        h, w, _ = draw_frame.shape

        if landmarks:
            # 1. Draw Eye Contours in modern Neon Cyan
            left_eye_indices = [33, 160, 159, 158, 133, 153, 145, 144]
            right_eye_indices = [362, 386, 385, 384, 263, 373, 374, 380]

            for idx in left_eye_indices:
                pt = landmarks.landmark[idx]
                cv2.circle(draw_frame, (int(pt.x * w), int(pt.y * h)), 2, (255, 255, 0), -1, lineType=cv2.LINE_AA)

            for idx in right_eye_indices:
                pt = landmarks.landmark[idx]
                cv2.circle(draw_frame, (int(pt.x * w), int(pt.y * h)), 2, (255, 255, 0), -1, lineType=cv2.LINE_AA)

            # 2. Draw Left & Right Iris centers in glowing Red
            l_iris = landmarks.landmark[468]
            r_iris = landmarks.landmark[473]
            cv2.circle(draw_frame, (int(l_iris.x * w), int(l_iris.y * h)), 3, (0, 0, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(draw_frame, (int(r_iris.x * w), int(r_iris.y * h)), 3, (0, 0, 255), -1, lineType=cv2.LINE_AA)

            # 3. Draw 3D Head Pose Axes starting from the nose tip
            if rvec is not None and tvec is not None:
                axis_length = 60.0
                axis_points = np.array([
                    (axis_length, 0.0, 0.0),  # X axis (Red) - Pitch
                    (0.0, axis_length, 0.0),  # Y axis (Green) - Yaw
                    (0.0, 0.0, axis_length)   # Z axis (Blue) - Roll
                ], dtype=np.float32)

                # Camera matrix approximation
                focal_length = w
                center = (w / 2, h / 2)
                camera_matrix = np.array([
                    [focal_length, 0, center[0]],
                    [0, focal_length, center[1]],
                    [0, 0, 1]
                ], dtype=np.float32)
                dist_coeffs = np.zeros((4, 1), dtype=np.float32)

                # Project 3D points onto 2D image plane
                nose_lm = landmarks.landmark[1]
                nose_2d = (int(nose_lm.x * w), int(nose_lm.y * h))
                
                img_pts, _ = cv2.projectPoints(
                    axis_points, rvec, tvec, camera_matrix, dist_coeffs
                )

                pt_x = tuple(img_pts[0].ravel().astype(int))
                pt_y = tuple(img_pts[1].ravel().astype(int))
                pt_z = tuple(img_pts[2].ravel().astype(int))

                # Draw 3D axis lines
                cv2.line(draw_frame, nose_2d, pt_x, (0, 0, 255), 2, lineType=cv2.LINE_AA)  # Red: X (pitch)
                cv2.line(draw_frame, nose_2d, pt_y, (0, 255, 0), 2, lineType=cv2.LINE_AA)  # Green: Y (yaw)
                cv2.line(draw_frame, nose_2d, pt_z, (255, 0, 0), 2, lineType=cv2.LINE_AA)  # Blue: Z (roll)

        # 4. Render HUD Panel
        cv2.rectangle(draw_frame, (10, 10), (280, 210), (25, 20, 15), -1) # Semi-opaque background
        cv2.rectangle(draw_frame, (10, 10), (280, 210), self.hud_border_color, 1)

        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(draw_frame, "MEDIAPIPE HUDBAR", (20, 30), font, 0.55, (255, 180, 0), 1, cv2.LINE_AA)
        
        # Display Stats
        cv2.putText(draw_frame, f"FPS: {fps:.1f}", (20, 55), font, 0.45, self.hud_text_color, 1, cv2.LINE_AA)
        cv2.putText(draw_frame, f"Yaw (L/R): {yaw:.1f} deg", (20, 75), font, 0.45, self.hud_text_color, 1, cv2.LINE_AA)
        cv2.putText(draw_frame, f"Pitch (U/D): {pitch:.1f} deg", (20, 95), font, 0.45, self.hud_text_color, 1, cv2.LINE_AA)
        cv2.putText(draw_frame, f"Roll (Tilt): {roll:.1f} deg", (20, 115), font, 0.45, self.hud_text_color, 1, cv2.LINE_AA)
        
        if features:
            cv2.putText(draw_frame, f"EAR (Blink): {features['ear_avg']:.3f}", (20, 145), font, 0.45, self.hud_success_color, 1, cv2.LINE_AA)
            cv2.putText(draw_frame, f"Iris H-Ratio: {features['h_ratio']:.3f}", (20, 165), font, 0.45, self.hud_success_color, 1, cv2.LINE_AA)
            cv2.putText(draw_frame, f"Iris V-Ratio: {features['v_ratio']:.3f}", (20, 185), font, 0.45, self.hud_success_color, 1, cv2.LINE_AA)

        # 5. Render Instructions Overlay
        if calibration_active:
            cv2.putText(draw_frame, "CALIBRATION ACTIVE", (20, h - 55), font, 0.6, self.hud_warning_color, 2, cv2.LINE_AA)
            cv2.putText(draw_frame, f"Look at target: {current_pt_name}", (20, h - 25), font, 0.50, self.hud_success_color, 1, cv2.LINE_AA)
        else:
            cv2.putText(draw_frame, "Press 'C' to Calibrate Gaze", (20, h - 55), font, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(draw_frame, "Press 'Q' to Quit App", (20, h - 25), font, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

        return draw_frame
