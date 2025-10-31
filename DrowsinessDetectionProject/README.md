Driver Drowsiness Detection (OpenCV, dlib, Python)
A real-time driver drowsiness detection and alerting system using the Eye Aspect Ratio (EAR). When eyes remain closed for a configured duration, an audible alarm is triggered to alert the user. The implementation uses OpenCV for video capture, dlib for facial landmarks, and a simple EAR-based temporal rule for robust detection.​

Features

Real-time face and eye landmark detection using dlib’s 68-point predictor.​
Eye Aspect Ratio (EAR) computation to detect eye closure duration.​
Configurable thresholds and consecutive-frame window to avoid false alerts from normal blinks.​
Plays a custom alarm sound when drowsiness is detected.​

Project Structure

drowsiness_detection.py — main script
shape_predictor_68_face_landmarks.dat — dlib landmark model file
assets/
alarm.mp3 — short alarm tone (1–2 seconds recommended)
requirements.txt — Python dependencies
README.md — this file

Reference guides for the EAR method and project concept are included here for clarity.​

Installation
Create and activate a virtual environment:

Windows (PowerShell):
python -m venv .venv
..venv\Scripts\Activate

macOS/Linux (bash):

python3 -m venv .venv
source .venv/bin/activate
Install dependencies:
pip install -r requirements.txt

Download model:

Place shape_predictor_68_face_landmarks.dat in the project root.
Note: dlib installation may require CMake and a C++ build toolchain. See platform-specific notes in common tutorials if build fails.​
Usage
Run: python drowsiness_detection.py
Quit: press q in the video window
A webcam window opens. If eyes remain closed beyond the configured frame window, the alarm plays. Using a short alarm file ensures the sound stops promptly after the event.​

Configuration
In drowsiness_detection.py:
EYE_AR_THRESH: float, EAR threshold for “eye closed” (typical 0.25–0.30; tune per camera/user).​
EYE_AR_CONSEC_FRAMES: int, number of consecutive frames below threshold to trigger alarm (default 48).​
Alarm file: update the filename passed to playsound in the check_drowsiness() thread call.
Detection time is approximately EYE_AR_CONSEC_FRAMES / FPS. For example, with 48 frames at 30 FPS ≈ 1.6 seconds.​

Measuring FPS
To estimate your webcam’s effective FPS, time how long it takes to read N frames, or overlay a live FPS counter in OpenCV. cv2.CAP_PROP_FPS may be unreliable for live feeds; timing-based methods are preferred.​

Requirements
Add to requirements.txt:

opencv-python
dlib
imutils
scipy
playsound==1.2.2

Ensure CMake and a working C++ compiler are available for dlib if installing from source. Many guides discuss platform-specific steps and potential pitfalls for dlib installs with OpenCV.​

How It Works

Detect face, predict 68 facial landmarks. Extract eye landmarks.​
Compute EAR: a ratio of vertical to horizontal eye landmark distances; lower EAR implies eye closure.​
Maintain a counter of consecutive frames with EAR below threshold; trigger alarm when the count exceeds the configured window.​

Tuning Tips

Raise EYE_AR_THRESH slightly if your camera underestimates eye closure; lower it if false positives occur.​
Adjust EYE_AR_CONSEC_FRAMES to match your FPS and desired alert latency (e.g., 32 for faster alerts, 64 for fewer false alarms).​
Use a short alarm clip to avoid long, uninterruptible plays with playsound.​

Hardware Roadmap (ESP32-CAM Option)

Future hardware version can run a lightweight eye-closure classifier on ESP32-CAM using TensorFlow Lite Micro, driving a buzzer and LED via GPIO. This requires collecting/training a compact model and deploying inference in C/C++ on-device.​

Troubleshooting

dlib install errors: ensure CMake and a C++ build toolchain are installed; consider prebuilt wheels where available.​
Alarm won’t stop: playsound can’t stop mid-play; use a short clip or switch to an audio library that supports stop/pause.​
Low FPS: reduce frame size, optimize processing, or use threading to improve responsiveness.​

Acknowledgments
EAR-based drowsiness detection and tutorial references inspired by widely cited guides and tutorials in the CV community.​