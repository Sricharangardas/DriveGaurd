# DriveGuard AI

DriveGuard AI is a local webcam prototype for exploring driver drowsiness indicators. It uses MediaPipe face landmarks and Eye Aspect Ratio (EAR) to estimate eye closure, then shows a visual warning and plays a short tone after sustained closure.

> **Prototype only:** This project is for learning and demonstration. It is not a certified automotive safety system and must not be relied on while driving.

## Current project status

| Phase | Status | What is available |
| --- | --- | --- |
| Day 1: setup and face landmarks | Implemented | Webcam check and MediaPipe face landmark preview |
| Day 2: eye monitoring | Implemented | Smoothed EAR value and open/closed eye display |
| Day 3: prolonged closure | Implemented; component checks passed | Closure timer, visible DROWSY warning, one beep per closure episode |
| Day 4: yawning and head posture | Implemented; synthetic checks passed | Sustained mouth-opening count and approximate head-pitch warning |
| Day 5: Streamlit dashboard and SQLite history | Implemented; database and page smoke checks passed | Local browser camera, live stats, charts, sessions, and event log |

Checks run in the project environment: synthetic EAR, closure, yawn, and head-pitch tests; SQLite session/event persistence; dashboard `AppTest` with the browser-only WebRTC camera component stubbed; and local Streamlit server health. Camera 0 returned a 640 x 480 frame, and one live frame went through MediaPipe, but no face was visible for that sample. Browser camera permissions and the live dashboard stream still need a manual check.

## Architecture

```text
Laptop webcam
    -> OpenCV frame capture (BGR)
    -> RGB conversion
    -> MediaPipe Face Landmarker (VIDEO mode)
    -> Eye landmark coordinates
    -> EAR calculation and five-frame smoothing
    -> Eye state and sustained-closure timer
    -> OpenCV overlay and Windows beep
    -> Streamlit dashboard and SQLite session/event history
```

The current scripts run locally and open the laptop webcam from Python. A cloud server cannot directly access a user's laptop camera. A hosted version would need a browser client to capture frames and send them to a service, or the monitoring process would stay local.

## Project structure

```text
DriveGaurd/
├── data/                       # Local SQLite database (ignored by Git)
├── models/                     # Downloaded MediaPipe model (ignored by Git)
├── src/
│   ├── webcam_test.py          # OpenCV webcam smoke check
│   ├── face_landmarks.py       # Face landmark preview
│   ├── eye_monitor.py          # Day 2 EAR and eye status
│   ├── drowsiness_monitor.py   # Standalone OpenCV monitor
│   ├── monitor_engine.py       # Shared per-frame detection engine
│   ├── storage.py              # SQLite session and event persistence
│   └── dashboard.py            # Streamlit UI with browser webcam input
├── tests/
│   ├── test_monitor_engine.py
│   ├── test_storage.py
│   └── test_dashboard_smoke.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Requirements

- Windows 10 or 11, 64-bit
- Python 3.10, 64-bit
- VS Code with the Microsoft Python extension
- Laptop webcam and camera access enabled for desktop apps
- Git

The local app uses Python, OpenCV, MediaPipe, NumPy, Streamlit, streamlit-webrtc, Pandas, and SQLite. The SQLite module is part of Python's standard library.

## Setup on Windows

Open the project folder in VS Code, then open a PowerShell terminal in that folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, allow it for the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Select `.venv\Scripts\python.exe` using **Python: Select Interpreter** in VS Code.

Download the MediaPipe Face Landmarker model once:

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile ".\models\face_landmarker.task"
```

The model file is excluded from Git; download it again on another computer.

## Run the demos

### 1. Check webcam access

```powershell
python .\src\webcam_test.py
```

Expected: a live camera window. Press **Q** to exit. If camera 0 cannot open, close other camera apps, check **Settings > Privacy & security > Camera**, or try index `1` in the script.

### 2. Preview face landmarks

```powershell
python .\src\face_landmarks.py
```

Expected: green points on the detected face and a landmark count in the window. Press **Q** to exit.

### 3. Monitor eye openness

```powershell
python .\src\eye_monitor.py
```

The preview shows a smoothed EAR and `OPEN` or `CLOSED`. The current threshold is `0.21`, averaged over five frames. These initial values may need tuning for a different camera, face, glasses, or lighting. Press **Q** to exit.

### 4. Detect prolonged closure

```powershell
python .\src\drowsiness_monitor.py
```

When the smoothed EAR stays below the threshold for two seconds, the preview displays a red DROWSY banner and plays one short Windows beep for that closure episode. Reopening the eyes clears the state and re-arms a future alert. Losing the face resets the timer. The alert count currently exists only in memory.

The same monitor estimates inner-mouth opening divided by mouth width. An opening above `MOUTH_OPEN_THRESHOLD` for at least `YAWN_HOLD_SECONDS` is counted once until the mouth closes. It estimates head pitch with OpenCV `solvePnP` using six face points; values below `HEAD_DOWN_PITCH_DEGREES` show an orange posture warning. These initial heuristics can misclassify speech, face angle, or camera position and may need tuning.

For a safe manual check, sit in front of the webcam while not driving. Confirm that a brief eye closure does not alert, holding both eyes closed past two seconds shows the banner and beeps, and reopening clears the warning. Press **Q** to exit.

For the Day 4 signals, sit in front of the webcam. Open your mouth briefly, then hold it open for over a second; the yawn count should increase once. Close your mouth and repeat to check it can count another episode. Then look straight ahead and gently tilt your head downward; watch the pitch and `HEAD DOWN` state. Return to neutral to see whether it clears. The head-pitch threshold is approximate and may need adjustment for your camera position.

The Day 4 synthetic checks passed for yawn episode timing, mouth-opening geometry, and recovered pitch angles. The camera and landmark pipeline processed a live frame, but no face was in view for that sample, so the yawn and head-down indicators still need a face-in-view check.

## Streamlit dashboard and SQLite history

Start the dashboard from the project root with the virtual environment active:

```powershell
python -m streamlit run src\dashboard.py --server.address 127.0.0.1
```

Open the localhost link printed in the terminal, click **START** in the camera panel, and allow camera access if the browser asks. The camera comes from the browser's local `getUserMedia` stream; the running Python process performs the frame processing on this computer. The app displays face/eye status, EAR, drowsiness alerts, yawn count, head posture, monitoring duration, session history, and recent events. The database is created at `data/driveguard.db` and is intentionally ignored by Git.

When the camera stream begins, a session row is created. Drowsiness and yawn events are inserted with UTC timestamps. When the stream ends, the session stores its end time, duration, frame count, average EAR, minimum EAR, and alert/yawn totals. The chart compares alert and yawn counts across recent sessions.

The dashboard is intended for local use. A hosted browser-camera app needs HTTPS for browser camera access and a working WebRTC network configuration; the server cannot open the user's laptop webcam directly.

Run the automated checks with:

```powershell
python -m unittest discover -s tests -v
```

## Known limitations

- EAR and closure duration are heuristics, not a medical or safety measurement.
- Lighting, glasses, face angle, camera position, and individual facial features can affect landmark quality and thresholds.
- The warning may miss drowsiness or trigger incorrectly; it must not be treated as a substitute for rest or safe driving practice.
- Yawn and head-pitch indicators are initial heuristics and still need a manual face-in-view check. The browser camera stream also needs a manual permission and live-preview check.

## Development roadmap

1. Day 1: environment setup, webcam access, and face landmarks.
2. Day 2: eye landmarks, EAR, and open/closed display.
3. Day 3: prolonged closure detection and audible/visible warning.
4. Day 4: yawn and basic downward head posture indicators. Implemented; live face-in-view check remains.
5. Day 5: Streamlit dashboard and SQLite session/event storage. Implemented; the browser camera still needs a manual check.
6. Day 6: test lighting, glasses, face positions, and tune thresholds.
7. Day 7: documentation, architecture diagram, demo material, and presentation.
