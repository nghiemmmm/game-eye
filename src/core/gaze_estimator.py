import numpy as np
import logging
import math

log = logging.getLogger(__name__)

class GazeEstimator:
    """
    Extracts eye features (iris ratios and EAR) and maps them to screen coordinates
    using a regression model fitted during calibration.
    """
    def __init__(self):
        # Regression coefficients for mapping features [1, h_ratio, v_ratio, yaw, pitch] -> screen X, Y
        # Initialized to None. If None, we fallback to a simple default mapping or require calibration.
        self.coeff_x = None
        self.coeff_y = None
        
        # EAR (Eye Aspect Ratio) baseline threshold for blink detection
        self.blink_threshold = 0.18
        
    def calculate_distance(self, p1, p2):
        """Calculates Euclidean distance between two 3D points."""
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

    def extract_features(self, landmarks, yaw, pitch):
        """
        Extracts eye aspect ratios, iris offsets, and head pose angles.
        
        :param landmarks: MediaPipe Face Mesh landmarks
        :param yaw: Head pose yaw in degrees
        :param pitch: Head pose pitch in degrees
        :return: A dictionary containing EAR, eye ratio features, and the raw feature vector.
        """
        if not landmarks:
            return None

        # Left Eye landmark indices
        l_outer = landmarks.landmark[33]
        l_inner = landmarks.landmark[133]
        l_top = landmarks.landmark[159]
        l_bottom = landmarks.landmark[145]
        l_iris = landmarks.landmark[468]

        # Right Eye landmark indices
        r_inner = landmarks.landmark[362]
        r_outer = landmarks.landmark[263]
        r_top = landmarks.landmark[386]
        r_bottom = landmarks.landmark[374]
        r_iris = landmarks.landmark[473]

        # 1. Compute Eye Aspect Ratio (EAR) for blinks
        ear_left = self.calculate_distance(l_top, l_bottom) / max(self.calculate_distance(l_outer, l_inner), 1e-6)
        ear_right = self.calculate_distance(r_top, r_bottom) / max(self.calculate_distance(r_outer, r_inner), 1e-6)
        ear_avg = (ear_left + ear_right) / 2.0

        # 2. Compute Iris horizontal and vertical relative ratios (scale invariant)
        # Left eye horizontal: how far iris center is from outer corner to inner corner
        h_left = (l_iris.x - l_outer.x) / max(l_inner.x - l_outer.x, 1e-6)
        # Right eye horizontal: how far iris center is from inner corner to outer corner
        h_right = (r_iris.x - r_inner.x) / max(r_outer.x - r_inner.x, 1e-6)
        h_ratio = (h_left + h_right) / 2.0

        # Vertical ratios
        v_left = (l_iris.y - l_top.y) / max(l_bottom.y - l_top.y, 1e-6)
        v_right = (r_iris.y - r_top.y) / max(r_bottom.y - r_top.y, 1e-6)
        v_ratio = (v_left + v_right) / 2.0

        # Feature vector for screen mapping regression: [1, h_ratio, v_ratio, yaw, pitch]
        feature_vector = np.array([1.0, h_ratio, v_ratio, yaw / 100.0, pitch / 100.0], dtype=np.float32)

        return {
            'ear_left': ear_left,
            'ear_right': ear_right,
            'ear_avg': ear_avg,
            'h_ratio': h_ratio,
            'v_ratio': v_ratio,
            'feature_vector': feature_vector
        }

    def is_blinking(self, ear_avg):
        """Returns True if user is blinking (both eyes closed)."""
        return ear_avg < self.blink_threshold

    def is_winking_left(self, ear_left, ear_right):
        """Returns True if only the left eye is closed (wink)."""
        return ear_left < self.blink_threshold and ear_right > (self.blink_threshold * 1.5)

    def is_winking_right(self, ear_left, ear_right):
        """Returns True if only the right eye is closed (wink)."""
        return ear_right < self.blink_threshold and ear_left > (self.blink_threshold * 1.5)

    def fit_calibration(self, calibration_data):
        """
        Fits a multivariate linear regression model to map eye/head features to screen coordinates.
        
        :param calibration_data: List of dicts with keys 'feature_vector' and 'screen_pos' (x, y)
        """
        if len(calibration_data) < 5:
            log.warning("Insufficient calibration points. Need at least 5 points.")
            return False

        A = []
        B_x = []
        B_y = []

        for pt in calibration_data:
            A.append(pt['feature_vector'])
            B_x.append(pt['screen_pos'][0])
            B_y.append(pt['screen_pos'][1])

        A = np.array(A, dtype=np.float32)
        B_x = np.array(B_x, dtype=np.float32)
        B_y = np.array(B_y, dtype=np.float32)

        # Apply L2 (Ridge) Regularization to constrain coefficients and stabilize mouse pointer speed.
        # This prevents ill-conditioned systems from magnifying noise and causing wild cursor jumps.
        lambda_reg = 0.25
        A_T_A = np.dot(A.T, A)
        reg_matrix = A_T_A + lambda_reg * np.eye(A.shape[1])
        
        self.coeff_x = np.linalg.solve(reg_matrix, np.dot(A.T, B_x))
        self.coeff_y = np.linalg.solve(reg_matrix, np.dot(A.T, B_y))

        log.info("Calibration successfully fit.")
        log.info(f"Coefficients X: {self.coeff_x}")
        log.info(f"Coefficients Y: {self.coeff_y}")
        return True

    def estimate_screen_coordinates(self, feature_vector, screen_width, screen_height):
        """
        Maps eye features to screen coordinates using fitted coefficients.
        If not calibrated, returns a default center-screen projection.
        
        :param feature_vector: feature vector extracted from frame
        :param screen_width: screen width in pixels
        :param screen_height: screen height in pixels
        :return: (screen_x, screen_y)
        """
        if self.coeff_x is None or self.coeff_y is None:
            # Fallback default: map h_ratio and v_ratio to standard range
            # Default h_ratio is usually around 0.45 - 0.55. Let's map it.
            h_ratio = feature_vector[1]
            v_ratio = feature_vector[2]
            
            # Simple linear mapping
            x = (h_ratio - 0.3) / 0.4  # Map [0.3, 0.7] to [0, 1]
            y = (v_ratio - 0.3) / 0.4
            
            x = np.clip(x, 0.0, 1.0) * screen_width
            y = np.clip(y, 0.0, 1.0) * screen_height
            return int(x), int(y)

        # Map using fitted regression coefficients
        x_mapped = np.dot(feature_vector, self.coeff_x)
        y_mapped = np.dot(feature_vector, self.coeff_y)

        # Clamp coordinates to screen boundaries
        x_mapped = np.clip(x_mapped, 0, screen_width)
        y_mapped = np.clip(y_mapped, 0, screen_height)

        return int(round(x_mapped)), int(round(y_mapped))

    def clean_calibration_samples(self, samples_list):
        """
        Filters multi-frame feature vectors collected for a single calibration point.
        Applies outlier rejection (blinks, data anomalies) and returns the robust average vector.
        
        :param samples_list: List of numpy arrays containing [1, h_ratio, v_ratio, yaw/100, pitch/100]
        :return: Averaged, clean feature numpy array
        """
        if not samples_list:
            return None

        valid_samples = []
        for vec in samples_list:
            h_ratio = vec[1]
            v_ratio = vec[2]
            
            # Outlier rejection: if user blinks or tracks poorly, ratios shift radically.
            # Ratios should reside within natural bounds [0.15, 0.85] during steady focus
            if 0.15 <= h_ratio <= 0.85 and 0.15 <= v_ratio <= 0.85:
                valid_samples.append(vec)

        if not valid_samples:
            # Fallback: if all frames are rejected, return standard average to prevent crash
            return np.mean(samples_list, axis=0)

        # Return weighted/clean median or mean vector of stable frames
        return np.mean(valid_samples, axis=0)
