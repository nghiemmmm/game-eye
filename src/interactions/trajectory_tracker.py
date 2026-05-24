import numpy as np
import math
import logging

log = logging.getLogger(__name__)

class TrajectoryTracker:
    """
    Maintains a temporal history trail of the gaze cursor, normalizes paths, 
    and compares the user's drawing path to geometric templates (Star, Heart, Circle, Zig-Zag, A).
    Uses a resampling and distance-minimization algorithm for template similarity.
    """
    def __init__(self, max_points=200):
        self.max_points = max_points
        self.trail = []  # List of (x, y) coordinates
        self.templates = self._initialize_templates()

    def add_point(self, x, y):
        """Adds a gaze point to the rolling trail history."""
        self.trail.append((x, y))
        if len(self.trail) > self.max_points:
            self.trail.pop(0)

    def clear(self):
        """Clears the gaze trail history."""
        self.trail = []

    def get_trail(self):
        """Returns the current gaze trail."""
        return self.trail

    def _initialize_templates(self):
        """Generates coordinate templates normalized inside a [0.0, 1.0] bounding box."""
        templates = {}

        # 1. Circle Template (36 points)
        circle_pts = []
        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            # Center at (0.5, 0.5), Radius 0.4
            cx = 0.5 + 0.4 * math.cos(rad)
            cy = 0.5 + 0.4 * math.sin(rad)
            circle_pts.append((cx, cy))
        templates['circle'] = circle_pts

        # 2. Star Template (5-point star, 11 points)
        star_pts = []
        # Outer radius 0.45, Inner radius 0.18, Center (0.5, 0.5)
        for i in range(11):
            rad = i * (2.0 * math.pi / 10.0) - math.pi / 2.0
            r = 0.45 if i % 2 == 0 else 0.18
            cx = 0.5 + r * math.cos(rad)
            cy = 0.5 + r * math.sin(rad)
            star_pts.append((cx, cy))
        templates['star'] = star_pts

        # 3. Heart Template (40 points)
        heart_pts = []
        for t in np.linspace(0, 2 * math.pi, 40):
            # Parametric heart equations
            x = 16 * (math.sin(t) ** 3)
            y = 13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t)
            # Scale and translate to fit [0.15, 0.85] inside [0, 1] box
            nx = 0.5 + x / 36.0
            ny = 0.5 - y / 36.0 # Invert Y for screen space
            heart_pts.append((nx, ny))
        templates['heart'] = heart_pts

        # 4. Zig-Zag Template (rehab path, 10 points)
        zigzag_pts = [
            (0.1, 0.5), (0.2, 0.2), (0.3, 0.8), (0.4, 0.2), 
            (0.5, 0.8), (0.6, 0.2), (0.7, 0.8), (0.8, 0.2), (0.9, 0.5)
        ]
        templates['zigzag'] = zigzag_pts

        # 5. Letter 'A' Template (6 points)
        templates['letter_a'] = [
            (0.2, 0.8),  # Bottom-Left
            (0.5, 0.1),  # Top
            (0.8, 0.8),  # Bottom-Right
            (0.65, 0.5), # Mid-Right
            (0.35, 0.5), # Mid-Left
            (0.65, 0.5)  # Back to Mid-Right
        ]

        return templates

    def resample_path(self, path, num_output_points=50):
        """
        Resamples a coordinate path to contain exactly num_output_points 
        equidistant points along the path length.
        """
        if len(path) < 2:
            return path * num_output_points if path else []

        path = np.array(path, dtype=np.float32)
        # Calculate lengths of each segment
        deltas = np.diff(path, axis=0)
        segment_lengths = np.sqrt((deltas ** 2).sum(axis=1))
        cumulative_lengths = np.insert(np.cumsum(segment_lengths), 0, 0.0)
        
        total_length = cumulative_lengths[-1]
        if total_length == 0:
            return [tuple(path[0])] * num_output_points

        # Query distances
        query_distances = np.linspace(0.0, total_length, num_output_points)

        resampled_x = np.interp(query_distances, cumulative_lengths, path[:, 0])
        resampled_y = np.interp(query_distances, cumulative_lengths, path[:, 1])

        return [(float(x), float(y)) for x, y in zip(resampled_x, resampled_y)]

    def normalize_path(self, path):
        """
        Scales and shifts a path to fill a [0.0, 1.0] bounding box, 
        making it translation and scale invariant.
        """
        if len(path) < 2:
            return path

        pts = np.array(path, dtype=np.float32)
        min_vals = pts.min(axis=0)
        max_vals = pts.max(axis=0)
        ranges = max_vals - min_vals

        # Prevent divide-by-zero for straight vertical/horizontal lines
        ranges[ranges == 0.0] = 1.0

        normalized = (pts - min_vals) / ranges
        return [(float(p[0]), float(p[1])) for p in normalized]

    def calculate_similarity(self, template_name):
        """
        Compares the current gaze trail to a designated template.
        Resamples both paths, normalizes coordinates, and computes the 
        average Euclidean point distance.
        
        :param template_name: 'circle', 'star', 'heart', 'zigzag', 'letter_a'
        :return: (similarity_score, completion_percentage)
        """
        if len(self.trail) < 10:
            return 0.0, 0.0

        if template_name not in self.templates:
            log.error(f"Template {template_name} not found.")
            return 0.0, 0.0

        template = self.templates[template_name]

        # 1. Normalize and Resample the template
        resampled_tpl = self.resample_path(template, 60)

        # 2. Normalize and Resample user trail
        norm_trail = self.normalize_path(self.trail)
        resampled_trail = self.resample_path(norm_trail, 60)

        # 3. Calculate average point distance
        distances = []
        for p_u, p_t in zip(resampled_trail, resampled_tpl):
            dist = math.sqrt((p_u[0] - p_t[0])**2 + (p_u[1] - p_t[1])**2)
            distances.append(dist)

        avg_dist = sum(distances) / len(distances)

        # Map average distance to a premium percentage score (0% to 100%)
        # A distance of 0.25 is mapped to ~0%. A perfect match (0.0 distance) is 100%.
        similarity_score = max(0.0, min(100.0, 100.0 * (1.0 - avg_dist * 4.0)))

        # Completion estimation based on trail coverage spread
        completion = min(100.0, (len(self.trail) / self.max_points) * 100.0)

        return float(round(similarity_score, 1)), float(round(completion, 1))
