# DriveGuard AI

DriveGuard AI is a local webcam prototype for exploring driver drowsiness indicators. It uses MediaPipe face landmarks and Eye Aspect Ratio (EAR) to estimate eye closure, then shows a visual warning and plays a short tone after sustained closure.

> **Prototype only:** This project is for learning and demonstration. It is not a certified automotive safety system and must not be relied on while driving.

## Current project status

| Phase | Status | What is available |
| --- | --- | --- |
| Day 1: setup and face landmarks | Implemented | Webcam check and MediaPipe face landmark preview |
| Day 2: eye monitoring | Implemented | Smoothed EAR value and open/closed eye display |
| Day 3: prolonged closure | Implemented; component checks passed | Closure timer, visible DROWSY warning, one beep per closure episode |
| Day 4: yawning and head posture | Pending | Not implemented yet |
| Streamlit dashboard and SQLite history | Pending | Not implemented yet |

Day 3 checks run in the project environment: Python imports and syntax compile; synthetic EAR values distinguished open and closed eye shapes; camera 0 returned a 640 x 480 frame; the closure state logic stayed quiet below two seconds, alerted once after the threshold, and re-armed after reopening; and the alarm function returned successfully. The visual banner has not yet been confirmed during a live eye-closure test.

## Architecture

```text
Laptop webcam
    -> OpenCV frame capture (BGR)
    -> RGB conversion
    -> MediaPipe Face Landmarker (VIDEO mode)
    -> Eye landmark coordinates
    -> EAR calculation and five-frame smoothing
    -> Eye state and sustained-closure timer
    -> OpenCV preview, visible warning, Windows beep
```

The current scripts run locally and open the laptop webcam from Python. A cloud server cannot directly access a user's laptop camera. A hosted version would need a browser client to capture frames and send them to a service, or the monitoring process would stay local.

## Project structure

```text
DriveGaurd/
├── data/                       # Reserved for the later SQLite database
├── models/                     # Downloaded MediaPipe model (ignored by Git)
├── src/
│   ├── webcam_test.py          # OpenCV webcam smoke check
│   ├── face_landmarks.py       # Face landmark preview
│   ├── eye_monitor.py          # Day 2 EAR and eye status
│   └── drowsiness_monitor.py   # Day 3 prolonged-closure warning
├── tests/                      # Reserved for automated tests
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

The current phase uses Python, OpenCV, MediaPipe, and NumPy. Streamlit, Pandas, and SQLite integration are planned for later phases.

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

For a safe manual check, sit in front of the webcam while not driving. Confirm that a brief eye closure does not alert, holding both eyes closed past two seconds shows the banner and beeps, and reopening clears the warning. Press **Q** to exit.

## Known limitations

- EAR and closure duration are heuristics, not a medical or safety measurement.
- Lighting, glasses, face angle, camera position, and individual facial features can affect landmark quality and thresholds.
- The warning may miss drowsiness or trigger incorrectly; it must not be treated as a substitute for rest or safe driving practice.
- Yawn detection, head posture, event persistence, analytics, and the Streamlit dashboard are not implemented yet.

## Development roadmap

1. Day 1: environment setup, webcam access, and face landmarks.
2. Day 2: eye landmarks, EAR, and open/closed display.
3. Day 3: prolonged closure detection and audible/visible warning.
4. Day 4: yawn and basic downward head posture indicators.
5. Day 5: Streamlit dashboard and SQLite session/event storage.
6. Day 6: test lighting, glasses, face positions, and tune thresholds.
7. Day 7: documentation, architecture diagram, demo material, and presentation.
