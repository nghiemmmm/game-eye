import os
import sys
import cv2
import time
import logging
import argparse
import threading
import queue
import numpy as np

# Ensure absolute imports inside src directory work correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.face_mesh_runner import FaceMeshRunner
from core.head_pose import HeadPoseEstimator
from core.gaze_estimator import GazeEstimator
from core.filter import AdaptiveEMAFilter
from core.calibration import CalibrationManager
from controllers.mouse_controller import MouseController
from views.visualizer import Visualizer
from input_feeder import InputFeeder

# Web Server & Game Engine Imports
from views.web_server import run_server, gaze_queue, active_game_state
from games.cat_mouse_game import CatMouseGame
from games.eye_draw_game import EyeDrawGame
from games.coloring_game import ColoringGame
from games.blink_challenge import BlinkChallenge
from games.clinical_rehab_game import ClinicalRehabGame

# Core Gaze Interaction Layer
from interactions.gaze_cursor import GazeCursor
from interactions.fixation_detector import FixationDetector
from interactions.blink_actions import BlinkActions
from debug.gaze_debug_overlay import GazeDebugOverlay
from interactions.interaction_mode_manager import InteractionModeManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("MainPipeline")

def build_argparser():
    parser = argparse.ArgumentParser(description="MediaPipe AI Eye Rehabilitation Gaming Console")
    parser.add_argument(
        '-i', type=str, required=False, default='cam',
        help="Path to image/video file, or specify 'cam' for live webcam feed (default: 'cam')"
    )
    parser.add_argument(
        '-no_vis', action='store_true',
        help="Disable local OpenCV HUD visualization window (useful for background web operation)"
    )
    parser.add_argument(
        '-port', type=int, required=False, default=5000,
        help="Port to host the rehabilitation web dashboard (default: 5000)"
    )
    parser.add_argument(
        '-debug', action='store_true',
        help="Activates local OpenCV window showing stabilization vectors and deadzones"
    )
    parser.add_argument(
        '-ema', action='store_true',
        help="Fallback to legacy Adaptive EMA filter instead of the new speed-adaptive One Euro Filter"
    )
    parser.add_argument(
        '-relative', action='store_true',
        help="Activate Analog Joystick relative steering instead of standard absolute mapping"
    )
    parser.add_argument(
        '-enable_os_mouse', action='store_true',
        help="Enable actual OS mouse cursor overriding control (disabled by default)"
    )
    return parser

def main():
    args = build_argparser().parse_args()
    log.info("Starting AI Eye Rehabilitation Platform...")

    # 1. Initialize core system hardware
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
    debug_overlay = GazeDebugOverlay()
    
    show_vis = not args.no_vis
    is_debug = args.debug

    # 2. Initialize Gaze Interaction & Game engines
    interaction_manager = InteractionModeManager(enable_os_mouse=args.enable_os_mouse)
    gaze_cursor = GazeCursor(screen_w, screen_h, coord_filter)
    
    # Configure stabilization filters based on CLI arguments
    if args.ema:
        gaze_cursor.active_filter = 'ema'
        log.info("Active Stabilizer Filter: Legacy Adaptive EMA Filter")
    else:
        gaze_cursor.active_filter = 'one_euro'
        log.info("Active Stabilizer Filter: Advanced One Euro Filter (Recommended)")

    if args.relative:
        gaze_cursor.control_mode = 'relative'
        log.info("Active Movement Mode: Analog Joystick Relative Movement")
    else:
        gaze_cursor.control_mode = 'absolute'
        log.info("Active Movement Mode: Decoupled Smooth Absolute Mapping")

    blink_actions = BlinkActions()
    fixation_detector = FixationDetector()

    cat_mouse = CatMouseGame(screen_w, screen_h)
    eye_draw = EyeDrawGame()
    coloring = ColoringGame(screen_w, screen_h)
    blink_challenge = BlinkChallenge(screen_w, screen_h)
    clinical_rehab = ClinicalRehabGame(screen_w, screen_h)

    # 3. Spin up background Flask Web Server thread
    server_thread = threading.Thread(target=run_server, args=(args.port,), daemon=True)
    server_thread.start()

    # OpenCV Window setup if local visualization enabled
    window_name = "Computer Pointer Controller"
    if show_vis:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if calibrator.screen_width > 1200:
            cv2.resizeWindow(window_name, 960, 540)

    # State trackers & multi-frame calibration buffers
    is_calibrated = False
    collecting_calibration = False
    calibration_buffer = []
    calibration_buffer_target = 15  # Collect 15 frames for outlier rejection and averaging
    
    # FPS measurement
    prev_time = time.time()
    fps = 30.0

    # Rate-limiting / FPS Decoupling
    last_cursor_update_time = time.time()
    cursor_update_interval = 0.04  # Decouple cursor update FPS to ~25Hz to suppress jitter

    log.info("Pipeline and web server loaded successfully. Open http://localhost:5000 in your browser.")

    try:
        for frame in feed.next_batch():
            if frame is None:
                log.info("End of input stream reached.")
                break

            # Handle local keyboard shortcuts
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                log.info("Exiting on user request.")
                break
            elif key == ord('c'):
                log.info("Activating Calibration Mode...")
                calibrator.start()
                gaze_cursor.reset()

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

            # Process frontend event queued in active_game_state
            if active_game_state.get('pending_event'):
                event_name = active_game_state['pending_event']
                log.info(f"Processing frontend event: {event_name}")
                interaction_manager.process_event(event_name)
                active_game_state['pending_event'] = None

            # Handle interactive Calibration triggers from Web Console
            if active_game_state['calibration_trigger']:
                log.info("Calibration triggered from web dashboard.")
                interaction_manager.process_event('CALIBRATION_STARTED')
                calibrator.start()
                gaze_cursor.reset()
                active_game_state['calibration_trigger'] = False

            # Check Calibration states
            if calibrator.is_active:
                if show_vis:
                    calib_frame = calibrator.draw_calibration_screen()
                    cv2.imshow(window_name, calib_frame)

                # Initiate multi-frame calibration buffer collection
                trigger_capture = key == ord(' ') or active_game_state['calibration_point_record']
                if trigger_capture and features is not None and not collecting_calibration:
                    collecting_calibration = True
                    calibration_buffer = []
                    log.info(f"Collecting {calibration_buffer_target} stable frames for point {calibrator.current_point_idx + 1}...")
                    active_game_state['calibration_point_record'] = False

                if collecting_calibration:
                    if features is not None:
                        calibration_buffer.append(features['feature_vector'])
                    
                    if len(calibration_buffer) >= calibration_buffer_target:
                        # Perform outlier-rejection and averaging
                        clean_vector = gaze.clean_calibration_samples(calibration_buffer)
                        finished = calibrator.record_point(clean_vector)
                        collecting_calibration = False
                        calibration_buffer = []
                        
                        if finished:
                            success = gaze.fit_calibration(calibrator.collected_data)
                            is_calibrated = success
                            gaze_cursor.reset()
                continue

            # Tracking calculations
            smooth_x, smooth_y = gaze_cursor.get_position()
            pred_x, pred_y = smooth_x, smooth_y
            blink_event = None

            if landmarks and features is not None:
                # Update Blink/Wink events ONLY if blink interaction is active in current mode
                if interaction_manager.is_blink_active():
                    blink_event = blink_actions.update(features['ear_left'], features['ear_right'])
                else:
                    blink_actions.reset()
                    blink_event = None

                # Pointer movement mapping
                raw_x, raw_y = gaze.estimate_screen_coordinates(
                    features['feature_vector'], screen_w, screen_h
                )
                
                # Decouple tracking frequency from cursor update frequency (FPS Decoupling)
                if curr_time - last_cursor_update_time >= cursor_update_interval:
                    interaction_manager.update_transitions()
                    pred_x, pred_y = gaze_cursor.update(raw_x, raw_y, interaction_manager.smoothing_scale)
                    last_cursor_update_time = curr_time
                    
                    # Move real OS mouse cursor ONLY if calibrated, enable_os_mouse is True, and not in browser-exclusive mode
                    if is_calibrated and interaction_manager.enable_os_mouse and active_game_state['mode'] == 'none':
                        mouse.move(pred_x, pred_y)
                else:
                    # Return current smoothed positions
                    smooth_x, smooth_y = gaze_cursor.get_position()
                    pred_x, pred_y = smooth_x, smooth_y

            # Handle Gaze Tracing clears
            if active_game_state['draw_state'] == 'reset':
                eye_draw.reset()
                active_game_state['draw_state'] = 'stop'

            # 4. GAME ENGINE LAYER COORDINATION
            game_metrics = None
            active_game = active_game_state['mode']

            if active_game == 'cat_mouse':
                cat_mouse.update_target()
                game_metrics = cat_mouse.evaluate_gaze(pred_x, pred_y)
                
            elif active_game == 'draw':
                # Sync drawing states
                if active_game_state['draw_state'] == 'start' and not eye_draw.is_drawing:
                    eye_draw.start_drawing()
                elif active_game_state['draw_state'] == 'stop' and eye_draw.is_drawing:
                    eye_draw.stop_drawing()
                
                eye_draw.select_template(active_game_state['draw_template'])
                game_metrics = eye_draw.update(pred_x, pred_y)
                
            elif active_game == 'coloring':
                # Track dwell fixation
                is_fixed, _, fx, fy = fixation_detector.update(pred_x, pred_y)
                hovered = coloring.check_hover(pred_x, pred_y)
                
                # Fill on blink event trigger
                if blink_event == 'blink':
                    coloring.trigger_fill()
                    
                game_metrics = {
                    'regions': coloring.regions,
                    'hovered_id': coloring.hovered_region_id,
                    'score': coloring.score,
                    'active_color': coloring.colors_palette[coloring.active_color_idx],
                    'completion': coloring.get_completion_percentage()
                }
                
            elif active_game == 'blink':
                # Sync active configuration from frontend
                blink_challenge.select_mode(active_game_state['blink_profile'])
                
                # Update positions
                targets = blink_challenge.update_targets()
                
                # If there's a blink event, register it
                res = None
                if blink_event:
                    res = blink_challenge.register_blink_event(blink_event)
                
                # Retrieve current session metrics
                focus_dur = time.time() - blink_challenge.focus_start_time
                game_metrics = {
                    'targets': targets,
                    'score': res['score'] if res else blink_challenge.score,
                    'score_added': res['score_added'] if res else 0,
                    'combo': res['combo'] if res else blink_challenge.combo,
                    'max_combo': res['max_combo'] if res else blink_challenge.max_combo,
                    'latency_ms': res['latency_ms'] if res else 0,
                    'rating': res['rating'] if res else '',
                    'fatigue_index': res['fatigue_index'] if res else float(round(blink_challenge.fatigue_index, 1)),
                    'perfect_count': res['perfect_count'] if res else blink_challenge.perfect_count,
                    'great_count': res['great_count'] if res else blink_challenge.great_count,
                    'good_count': res['good_count'] if res else blink_challenge.good_count,
                    'miss_count': res['miss_count'] if res else blink_challenge.miss_count,
                    'missed_timing_count': res['missed_timing_count'] if res else blink_challenge.missed_timing_count,
                    'focus_duration': res['focus_duration'] if res else float(round(focus_dur, 1)),
                    'active_mode': blink_challenge.active_mode
                }
                
            elif active_game == 'clinical_rehab':
                # Sync sliding configuration variables from frontend state
                clinical_rehab.select_mode(active_game_state['rehab_profile'])
                clinical_rehab.speed = active_game_state['rehab_speed']
                clinical_rehab.size = active_game_state['rehab_size']
                clinical_rehab.complexity = active_game_state['rehab_complexity']
                
                # Update target coordinates
                clinical_rehab.update_target()
                
                # Evaluate eye tracking metrics
                game_metrics = clinical_rehab.evaluate_gaze(pred_x, pred_y)

            # 5. PUSH PACKETS TO BROWSER SSE STREAM
            sse_packet = {
                'fps': fps,
                'gaze_x': pred_x,
                'gaze_y': pred_y,
                'ear_l': features['ear_left'] if features else 0.3,
                'ear_r': features['ear_right'] if features else 0.3,
                'is_calibrated': is_calibrated,
                'active_game': active_game,
                'blink_event': blink_event,
                'game_metrics': game_metrics,
                'interaction_mode': interaction_manager.current_mode,
                'template_points': eye_draw.tracker.templates.get(eye_draw.active_template, []) if active_game == 'draw' else []
            }

            # Non-blocking thread-safe push
            if not gaze_queue.full():
                gaze_queue.put_nowait(sse_packet)
            else:
                try:
                    gaze_queue.get_nowait()
                    gaze_queue.put_nowait(sse_packet)
                except queue.Empty:
                    pass

            # 6. LOCAL VISUALIZATION & DEBUG OVERLAYS
            if show_vis:
                if is_debug and landmarks and features is not None:
                    # Draw visual deadzone circles and vectors in debug mode
                    annotated_frame = debug_overlay.draw(
                        frame, gaze_cursor.raw_x, gaze_cursor.raw_y, 
                        pred_x, pred_y, gaze_cursor.dead_zone.radius_threshold, 
                        gaze_cursor.is_locked, gaze_cursor.velocity_x, gaze_cursor.velocity_y,
                        gaze_cursor.active_filter.upper()
                    )
                elif landmarks and features is not None:
                    annotated_frame = visualizer.draw(
                        frame, landmarks, yaw, pitch, roll, rvec, tvec, 
                        features, False, "", fps
                    )
                else:
                    annotated_frame = frame.copy()
                    blink_on = int(time.time() * 2) % 2 == 0
                    banner_color = (0, 0, 255) if blink_on else (0, 0, 120)
                    cv2.rectangle(annotated_frame, (w // 2 - 220, h // 2 - 30), (w // 2 + 220, h // 2 + 30), banner_color, -1)
                    cv2.putText(
                        annotated_frame, "FACE LOST - SEARCHING...", 
                        (w // 2 - 180, h // 2 + 8), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA
                    )
                    annotated_frame = visualizer.draw(
                        annotated_frame, None, 0.0, 0.0, 0.0, None, None, 
                        None, False, "", fps
                    )
                cv2.imshow(window_name, annotated_frame)

    except KeyboardInterrupt:
        log.info("Interrupted by keyboard.")

    finally:
        # Resource cleanup
        feed.close()
        mesh_runner.close()
        cv2.destroyAllWindows()
        log.info("Cleaned up resources. Platform stopped.")

if __name__ == '__main__':
    main()