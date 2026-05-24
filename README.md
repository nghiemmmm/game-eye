# GameEye AI: Eye Rehabilitation & Gaming Platform

Welcome to **GameEye AI**, a state-of-the-art **AI-Powered Eye Rehabilitation and Gaming Platform**! This console has been transformed from a legacy Intel OpenVINO pointer project into a highly modular, browser-based, interactive gaming suite using modern **MediaPipe Face Mesh** and **Flask Server-Sent Events (SSE)**.

Designed with clinical accessibility in mind, GameEye AI tracks eye movement, facial landmarks, and head pose in real-time, providing smooth, stable, and highly responsive gaze interaction without needing heavy local installations or proprietary hardware.

---

## 🚀 Key Features

* **Legacy-Free Architecture**: Operates fully on **MediaPipe (0.10.x)** and **OpenCV** — no XML/BIN models, Intel OpenVINO tools, or legacy C++ engines required.
* **Hybrid Web Coordination**: High-performance backend tracking runs in Python, while the user interfaces and game surfaces are rendered dynamically inside any modern web browser via a high-fidelity **Glassmorphic Cyber-HUD Dashboard**.
* **New Interaction Philosophy**: 
  * **Outside Gameplay**: Standard physical mouse, keyboard, and touchpad controls are untouched for standard browser navigation. Gaze tracking runs silently in the background to supply live diagnostics.
  * **In Gameplay**: Switching to training sessions locks physical cursors and enables dedicated **Eye Control Mode** (custom visual canvas pointer, blink-clicking, and dwell fixations).
* **6-Stage Custom Gaze Stabilization Layer**:
  * *Adaptive One Euro Filter*: Modulates cutoff frequency based on eye velocity to capture saccades instantly while freezing micro-tremor jitters during focus.
  * *Tremor Dead Zone*: Suppresses involuntary micro-saccades using a sliding interpolation radius.
  * *Fixation Centroid Lock*: Freezes coordinates on target regions during focused looks, unlocking instantly upon deliberate eye movement.
  * *Velocity Clamping*: Clamps sudden coordinate teleportations caused by blink occlusions or noise.
  * *Relative Analog Joystick Mode*: Translates eye displacement from the screen center into drift steering speeds (like a physical analog joystick) for accessibility.
  * *Ridge L2 Regression Fit*: Bounds coordinate calibration matrices to prevent mathematical over-sensitivity.

---

## 📂 Project Architecture

```
┣ bin/
┃ ┗ demo.mp4                    # Pre-compiled high-quality demo video for local testing
┣ src/
┃ ┣ controllers/
┃ ┃ ┗ mouse_controller.py       # Core native OS cursor wrapper
┃ ┣ core/
┃ ┃ ┣ face_mesh_runner.py       # MediaPipe Face Mesh landmark pipelines
┃ ┃ ┣ head_pose.py              # PnP head orientation estimation
┃ ┃ ┣ gaze_estimator.py         # Regularized mapping & sample cleaner
┃ ┃ ┣ one_euro_filter.py        # 2D speed-adaptive tremor filter
┃ ┃ ┗ filter.py                 # Legacy Adaptive EMA filter wrapper
┃ ┣ debug/
┃ ┃ ┗ gaze_debug_overlay.py     # Live OpenCV HUD vector dashboard overlay
┃ ┣ games/
┃ ┃ ┣ cat_mouse_game.py         # Mèo & Chuột (Smooth Pursuit Trainer)
┃ ┃ ┣ eye_draw_game.py          # Gaze Canvas (Shape Tracing Trainer)
┃ ┃ ┣ coloring_game.py          # Tô Màu Dwell (Fixation Dwell & Fill)
┃ ┃ ┗ blink_challenge.py        # Blink Rhythm Challenge (Fatigue & Delay Tracker)
┃ ┣ interactions/
┃ ┃ ┣ interaction_mode_manager.py # Controls NORMAL, EYE_GAME, and CALIBRATION states
┃ ┃ ┣ gaze_cursor.py            # Coordinate stabilization pipeline coordinator
┃ ┃ ┣ fixation_lock.py          # Spatial-temporal dwell coordinate latch
┃ ┃ ┣ fixation_detector.py      # In-game Dwell and target hit-tester
┃ ┃ ┣ deadzone_filter.py        # Micro-tremor suppressor
┃ ┃ ┣ velocity_filter.py        # Teleportation spike blocker
┃ ┃ ┣ gaze_predictor.py         # Latency-compensating extrapolator
┃ ┃ ┣ blink_actions.py          # EAR wink and blink gesture classifier
┃ ┃ ┗ trajectory_tracker.py     # Equidistant trajectory shape similarity calculator
┃ ┣ views/
┃ ┃ ┣ web_server.py             # Flask Web Server & SSE Stream Controller
┃ ┃ ┗ visualizer.py             # OpenCV local window drawing engine
┃ ┣ templates/
┃ ┃ ┗ index.html                # Premium Dashboard frontend UI and HTML5 game surfaces
┃ ┗ main.py                     # Primary pipeline coordinator & entrypoint
┣ requirements.txt              # Strict version-locked project dependencies
┗ README.md                     # This file
```

---

## ⚙️ Project Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/nghiemmmm/game-eye.git
cd game-eye
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install strictly version-locked dependencies
```bash
pip install -r requirements.txt
```
> **Note**: To prevent compiled MediaPipe C++ symbol lookup crashes on newer environments, our pipeline utilizes a strict lock on `numpy==1.26.4` and `mediapipe==0.10.14`.

---

## 🎮 How to Run

Launch the platform coordinator from the repository root directory. The web console will serve at **`http://localhost:5000`**.

### 1. Standard Live Web Cam Feed (Default)
Runs gaze-tracking in the background. Use the dashboard via physical mouse controls; when entering games, gaze training will activate automatically.
```bash
python src/main.py
```

### 2. Run with Video File Input (Testing)
Ideal for testing setup correctness, debugging filters, or running on systems without a connected camera.
```bash
python src/main.py -i bin/demo.mp4
```

### 3. Debug Overlay Mode
Launches a local OpenCV pop-up window detailing stabilization vectors, raw gaze targets, dead zone circle boundaries, and fixation lock indicators.
```bash
python src/main.py -debug
```

### 4. Enable Native Desktop OS Cursor Control
Overriding the desktop mouse cursor with eye tracking is **disabled by default** to avoid micro-jitters outside of gameplay. If you wish to let eye tracking control the actual OS cursor:
```bash
python src/main.py -enable_os_mouse
```

### 5. Advanced Stabilizer CLI Modifiers
* **Relative Analog Joystick Steering**: Activates analog drift movement where looking away from the screen center acts as a progressive virtual joystick (great for motor-impaired users):
  ```bash
  python src/main.py -relative
  ```
* **Fallback legacy EMA filter**: Switches core stabilizers from the advanced One Euro Filter to the legacy Adaptive Exponential Moving Average (EMA) filter:
  ```bash
  python src/main.py -ema
  ```
* **Headless Background Operation**: Suppresses the local OpenCV pop-up frame completely to operate fully inside browser views (saves CPU performance):
  ```bash
  python src/main.py -no_vis
  ```

---

## 🎯 Gameplay & Training Modules

1. **Mouse & Cat (Smooth Pursuit)**
   * **Rehab Focus**: Smooth continuous eye pursuit tracking.
   * **Rules**: Keep focus on the moving target Mouse. The Cat's chase speed adaptively adjusts based on your real-time **Smoothness** and **Accuracy** metrics.
2. **Gaze Canvas (Trajectory Tracing)**
   * **Rehab Focus**: Precision motor control.
   * **Rules**: Follow shape templates (Circle, Star, Heart, Letter A) with your gaze. Press `SPACE` to start/stop drawing; compares paths using equidistant resampled similarity scores.
3. **Coloring Dwell (Fixation & Blink)**
   * **Rehab Focus**: Concentrated fixation lock & cognitive motor trigger.
   * **Rules**: Hover your gaze (dwell) over canvas flower petals to highlight them. Perform a quick blink gesture to fill the active petal with neon color.
4. **Blink Rhythm (Fatigue Tracker)**
   * **Rehab Focus**: Eye response times & fatigue index monitoring.
   * **Rules**: Clear falling bubbles crossing the target line by performing double-blinks or single-eye left/right winks. A warning flashes if average reaction latency drops below safety baselines.

---

## 📈 Optimization & Visual HUD

* **Decoupled Update Frequency**: Face mesh tracking runs at maximum webcam capability, while streaming cursor packet rates are decoupled to **25Hz** to prune high-frequency tremors.
* **Pulsing Cyber Status Badge**: A glowing badge on the sidebar indicates active platform states:
  * <span style="color:#8c7fbc">●</span> `NORMAL MODE`
  * <span style="color:#00ff66">●</span> `EYE TRAINING ACTIVE`
  * <span style="color:#ff007f">●</span> `CALIBRATING`
  * <span style="color:#00e5ff">●</span> `DEBUG MODE`
* **SVG Radial Progress Rings**: Features a `1000ms` animated progress ring around calibration dots. This encourages the user to hold their eye focus completely steady during backend data collection, guaranteeing maximum calibration alignment.