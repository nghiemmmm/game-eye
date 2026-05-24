from interactions.trajectory_tracker import TrajectoryTracker
import logging

log = logging.getLogger(__name__)

class EyeDrawGame:
    """
    Game 2: Gaze Canvas (Eye Drawing Trainer).
    User draws geometrical paths or letters by tracking templates.
    Computes trace scoring, completion rate, and path template similarity.
    """
    def __init__(self, trajectory_tracker=None):
        self.tracker = trajectory_tracker or TrajectoryTracker(max_points=300)
        self.active_template = 'circle'
        
        self.similarity = 0.0
        self.completion = 0.0
        self.is_drawing = False
        self.score = 0

    def select_template(self, name):
        """Sets the target template and clears current trail."""
        self.active_template = name
        self.tracker.clear()
        self.similarity = 0.0
        self.completion = 0.0
        self.is_drawing = False
        log.info(f"EyeDrawGame active template updated to: {name.upper()}")

    def start_drawing(self):
        """Starts capturing drawing coordinates."""
        self.tracker.clear()
        self.is_drawing = True

    def stop_drawing(self):
        """Stops capturing and computes final results."""
        self.is_drawing = False
        # Award final score based on similarity and coverage
        final_score = int(self.similarity * (self.completion / 100.0) * 10)
        self.score += final_score
        return final_score

    def update(self, x, y):
        """
        Feeds eye coordinates, updates drawing trail, and recalculates scores.
        """
        if not self.is_drawing:
            return {
                'similarity': self.similarity,
                'completion': self.completion,
                'trail': [],
                'score': self.score
            }

        # Add coordinate to trail buffer
        self.tracker.add_point(x, y)

        # Calculate path matching accuracy
        self.similarity, self.completion = self.tracker.calculate_similarity(self.active_template)

        return {
            'active_template': self.active_template,
            'similarity': self.similarity,
            'completion': self.completion,
            'trail': self.tracker.get_trail(),
            'score': self.score
        }

    def reset(self):
        self.tracker.clear()
        self.similarity = 0.0
        self.completion = 0.0
        self.is_drawing = False
        self.score = 0
