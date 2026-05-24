import cv2
import mediapipe as mp
import logging

log = logging.getLogger(__name__)

class FaceMeshRunner:
    """
    Wrapper around MediaPipe Face Mesh model with Iris refinement enabled.
    """
    def __init__(self, static_image_mode=False, max_num_faces=1, refine_landmarks=True, 
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        log.info("MediaPipe FaceMesh runner initialized successfully with refine_landmarks=True.")

    def process(self, frame):
        """
        Processes a single frame and returns the face landmarks for the first detected face.
        Converts the BGR image to RGB before feeding it to MediaPipe.
        
        :param frame: ndarray (BGR image from OpenCV)
        :return: NormalizedLandmarkList or None if no face is detected
        """
        if frame is None:
            return None
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # To improve performance, optionally mark the image as not writeable to pass by reference
        rgb_frame.flags.writeable = False
        results = self.face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True
        
        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0]
        return None

    def close(self):
        """
        Closes the Face Mesh resource runner.
        """
        self.face_mesh.close()
        log.info("MediaPipe FaceMesh runner closed.")
