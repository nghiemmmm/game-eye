import cv2
import numpy as np
import math

class HeadPoseEstimator:
    """
    Estimates head pose (yaw, pitch, roll) from MediaPipe Face Mesh landmarks
    using OpenCV cv2.solvePnP with a 3D generic facial model.
    """
    def __init__(self):
        # 3D model points of a generic human head
        # Nose tip, Chin, Left eye outer corner, Right eye outer corner, Left mouth corner, Right mouth corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip (index 1)
            (0.0, -330.0, -65.0),        # Chin (index 152)
            (-225.0, 170.0, -135.0),     # Left eye outer corner (index 33)
            (225.0, 170.0, -135.0),      # Right eye outer corner (index 263)
            (-150.0, -150.0, -125.0),    # Left mouth corner (index 61)
            (150.0, -150.0, -125.0)      # Right mouth corner (index 291)
        ], dtype=np.float32)

        # Corresponding MediaPipe landmark indices
        self.landmark_indices = [1, 152, 33, 263, 61, 291]

    def estimate(self, landmarks, frame_width, frame_height):
        """
        Estimates yaw, pitch, and roll of the head in degrees.
        
        :param landmarks: NormalizedLandmarkList from MediaPipe Face Mesh
        :param frame_width: width of the input image frame
        :param frame_height: height of the input image frame
        :return: (yaw, pitch, roll) in degrees, or (0, 0, 0) if calculation fails
        """
        if not landmarks:
            return 0.0, 0.0, 0.0, None, None

        image_points = []
        for idx in self.landmark_indices:
            lm = landmarks.landmark[idx]
            x = lm.x * frame_width
            y = lm.y * frame_height
            image_points.append((x, y))

        image_points = np.array(image_points, dtype=np.float32)

        # Camera intrinsics approximation
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.zeros((4, 1), dtype=np.float32) # Assuming no lens distortion

        # Solve Perspective-n-Point
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, 
            image_points, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0, None, None

        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        # Calculate Euler angles directly from the rotation matrix
        sy = math.sqrt(rotation_matrix[0, 0] * rotation_matrix[0, 0] + rotation_matrix[1, 0] * rotation_matrix[1, 0])
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            y = math.atan2(-rotation_matrix[2, 0], sy)
            z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            x = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            y = math.atan2(-rotation_matrix[2, 0], sy)
            z = 0

        # Convert to degrees
        pitch = math.degrees(x)
        yaw = math.degrees(y)
        roll = math.degrees(z)

        return yaw, pitch, roll, rotation_vector, translation_vector
