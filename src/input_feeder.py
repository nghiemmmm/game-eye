import os
import cv2
import logging

log = logging.getLogger(__name__)

class InputFeeder:
    """
    Streamlined class to capture frames from a webcam, video file, or static image.
    Optimized for smooth, real-time sequential frame delivery.
    """
    def __init__(self, input_file):
        """
        :param input_file: path to video/image file, or 'cam' for live webcam feed.
        """
        self.input_file = input_file
        self.input_type = None
        self.cap = None
        self._detect_input_type()

    def _detect_input_type(self):
        img_extensions = ['.png', '.bmp', '.jpg', '.jpeg', '.tif', '.webp']
        vid_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.webm']
        
        if self.input_file.lower() == 'cam':
            self.input_type = 'cam'
        else:
            _, ext = os.path.splitext(self.input_file.lower())
            if ext in img_extensions:
                self.input_type = 'image'
            elif ext in vid_extensions:
                self.input_type = 'video'
            else:
                # Default fallback
                self.input_type = 'video'
        log.info(f"InputFeeder detected type: {self.input_type.upper()}")

    def load_data(self):
        """
        Initializes the video capture device or reads the image file.
        """
        if self.input_type == 'cam':
            # Use CAP_DSHOW on Windows for ultra-fast camera initialization and high-resolution support
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                log.warning("CAP_DSHOW camera init failed, falling back to default OpenCV backend...")
                self.cap = cv2.VideoCapture(0)
        elif self.input_type == 'video':
            self.cap = cv2.VideoCapture(self.input_file)
        elif self.input_type == 'image':
            self.cap = cv2.imread(self.input_file)
            if self.cap is None:
                raise ValueError(f"Failed to read static image: {self.input_file}")
            
        if self.input_type in ['cam', 'video']:
            if not self.cap or not self.cap.isOpened():
                raise ValueError(f"Failed to open video source: {self.input_file}")
            
        log.info("Input source successfully initialized and loaded.")

    def next_batch(self):
        """
        Generator yielding one frame at a time.
        """
        if self.input_type == 'image':
            while True:
                # Keep returning copies of the static image
                yield self.cap.copy()
        else:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                yield frame

    def close(self):
        """
        Closes video capture stream and cleans up resources.
        """
        if self.cap is not None:
            if self.input_type in ['cam', 'video']:
                self.cap.release()
        log.info("InputFeeder stream closed successfully.")
