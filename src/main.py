import os
import sys
import cv2
import time
import logging
import argparse
import numpy as np

# Add src folder to sys.path to ensure absolute imports work correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.face_mesh_runner import FaceMeshRunner
from core.head_pose import HeadPoseEstimator
from core.gaze_estimator import GazeEstimator
from core.filter import AdaptiveEMAFilter
from core.calibration import CalibrationManager
from controllers.mouse_controller import MouseController
from views.visualizer import Visualizer
from input_feeder import InputFeeder

# Configure Logging with beautiful format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("MainPipeline")

def build_argparser():
    parser = argparse.ArgumentParser(description="MediaPipe Computer Pointer Controller")
    parser.add_argument(
        '-i', type=str, required=False, default='cam',
        help="Path to image/video file, or specify 'cam' for live webcam feed (default: 'cam')"
    )
    parser.add_argument(
        '-no_vis', action='store_true',
        help="Disable visualization window (useful for headless/background testing)"
    )
    return parser

def main():
    args = build_argparser().parse_args()
    show_vis = not args.no_vis
    log.info("Starting modern MediaPipe Gaze Tracking Pipeline...")

    # 1. Initialize Controller and Core modules
    mouse = MouseController()
    screen_w, screen_h = mouse.get_screen_size()

    feed = InputFeeder(args.i)
    feed.load_data()

    mesh_runner = FaceMeshRunner()
    head_pose = HeadPoseEstimator()
    gaze = GazeEstimator()
    coord_filter = AdaptiveEMAFilter()
    calibrator = CalibrationManager(screen_w, screen_h)
    visualizer = Visualizer()

    # 2. Main Window setup
    window_name = "Computer Pointer Controller"
    if show_vis:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if calibrator.screen_width > 1200:
            cv2.resizeWindow(window_name, 960, 540)

    # State variables
    blink_frames = 0
    wink_cooldown = 0
    is_calibrated = False
    
    # FPS measurement
    prev_time = time.time()
    fps = 30.0

    log.info("Pipeline modules loaded successfully. Press 'C' to start calibration, 'Q' to quit.")

    try:
        for frame in feed.next_batch():
            if frame is None:
                log.info("End of input stream reached.")
                break

            # Handle OpenCV keyboard inputs
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                log.info("Exiting on user request.")
                break
            elif key == ord('c'):
                log.info("Activating Calibration Mode...")
                calibrator.start()
                coord_filter.reset()

            # Calculate FPS
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            h, w, _ = frame.shape
            
            # Process frame with MediaPipe Face Mesh
            landmarks = mesh_runner.process(frame)

            # Features extracted
            features = None
            yaw, pitch, roll = 0.0, 0.0, 0.0
            rvec, tvec = None, None

            if landmarks:
                # Estimate Head Pose
                yaw, pitch, roll, rvec, tvec = head_pose.estimate(landmarks, w, h)
                
                # Extract gaze and blink features
                features = gaze.extract_features(landmarks, yaw, pitch)

            # State Logic: Check Calibration Mode
            if calibrator.is_active:
                # If in calibration mode, draw calibration canvas
                if show_vis:
                    calib_frame = calibrator.draw_calibration_screen()
                    cv2.imshow(window_name, calib_frame)

                # Capture calibration sample when SPACE is pressed
                if key == ord(' ') and features is not None:
                    finished = calibrator.record_point(features['feature_vector'])
                    if finished:
                        success = gaze.fit_calibration(calibrator.collected_data)
                        is_calibrated = success
                        coord_filter.reset()
                continue

            # Live tracking mode
            if landmarks and features is not None:
                # Check for blinks to trigger clicks
                ear_avg = features['ear_avg']
                
                if wink_cooldown > 0:
                    wink_cooldown -= 1

                # Click logic: dual-eye blink triggers LEFT click
                if gaze.is_blinking(ear_avg):
                    blink_frames += 1
                else:
                    # If blink duration was between 2 to 12 frames (~100ms - 400ms), trigger click
                    if 2 <= blink_frames <= 12 and wink_cooldown == 0:
                        mouse.click('left')
                        wink_cooldown = 15 # Avoid double triggering
                    blink_frames = 0

                # Pointer movement mapping
                if is_calibrated:
                    raw_x, raw_y = gaze.estimate_screen_coordinates(
                        features['feature_vector'], screen_w, screen_h
                    )
                    # Apply adaptive EMA smoothing to coordinate outputs
                    smooth_x, smooth_y = coord_filter.filter(raw_x, raw_y)
                    # Move pointer
                    mouse.move(smooth_x, smooth_y)
                else:
                    # Default mode before calibration: map relative eye movement
                    raw_x, raw_y = gaze.estimate_screen_coordinates(
                        features['feature_vector'], screen_w, screen_h
                    )
                    smooth_x, smooth_y = coord_filter.filter(raw_x, raw_y)
                    # Let conptr stay stationary or perform default slow track
                    # We can move conptr just for default testing feedback
                    mouse.move(smooth_x, smooth_y)

                # Draw standard annotated HUD overlay
                annotated_frame = visualizer.draw(
                    frame, landmarks, yaw, pitch, roll, rvec, tvec, 
                    features, False, "", fps
                )
            else:
                # Fallback display if face is lost
                annotated_frame = frame.copy()
                # Blinking warning banner for accessibility fail-safes
                blink_on = int(time.time() * 2) % 2 == 0
                banner_color = (0, 0, 255) if blink_on else (0, 0, 120)
                
                cv2.rectangle(annotated_frame, (w // 2 - 220, h // 2 - 30), (w // 2 + 220, h // 2 + 30), banner_color, -1)
                cv2.rectangle(annotated_frame, (w // 2 - 220, h // 2 - 30), (w // 2 + 220, h // 2 + 30), (255, 255, 255), 2)
                cv2.putText(
                    annotated_frame, "FACE LOST - SEARCHING...", 
                    (w // 2 - 180, h // 2 + 8), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA
                )
                
                # Render HUD panel with default empty fields
                annotated_frame = visualizer.draw(
                    annotated_frame, None, 0.0, 0.0, 0.0, None, None, 
                    None, False, "", fps
                )

            # Display main HUD
            if show_vis:
                cv2.imshow(window_name, annotated_frame)

    except KeyboardInterrupt:
        log.info("Interrupted by keyboard.")

    finally:
        # 3. Clean up resources
        feed.close()
        mesh_runner.close()
        cv2.destroyAllWindows()
        log.info("Cleaned up all resources. Pipeline stopped.")

if __name__ == '__main__':
    main()