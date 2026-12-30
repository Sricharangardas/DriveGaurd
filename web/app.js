const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const TASKS_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
const HISTORY_KEY = "driveguard-browser-history-v1";
const EAR_THRESHOLD = 0.21;
const CLOSED_EYE_SECONDS = 2;
const MOUTH_THRESHOLD = 0.5;
const YAWN_HOLD_SECONDS = 1;
const HEAD_DOWN_DEGREES = -15;

const $ = (id) => document.getElementById(id);
const video = $("camera");
const canvas = $("preview");
const ctx = canvas.getContext("2d", { alpha: false });
const startButton = $("start-button");
const stopButton = $("stop-button");
const cameraStatus = $("camera-status");
const errorMessage = $("error-message");

let stream = null;
let landmarker = null;
let animationHandle = null;
let audioContext = null;
let previousVideoTime = -1;
let lastInferenceTime = 0;
let sessionStartedAt = 0;
let frameCount = 0;
let faceFrameCount = 0;
let alertCount = 0;
let yawnCount = 0;
let totalEar = 0;
let minimumEar = null;
let closureStartedAt = null;
let alertedThisClosure = false;
let yawnStartedAt = null;
let countedThisYawn = false;
let earWindow = [];
let mouthWindow = [];

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function eyeAspectRatio(points) {
  const [p0, p1, p2, p3, p4, p5] = points;
  return (distance(p1, p5) + distance(p2, p4)) / (2 * distance(p0, p3));
}

function getEar(landmarks) {
  const left = [33, 160, 158, 133, 153, 144].map((i) => landmarks[i]);
  const right = [362, 385, 387, 263, 373, 380].map((i) => landmarks[i]);
  return (eyeAspectRatio(left) + eyeAspectRatio(right)) / 2;
}

function getMouthRatio(landmarks) {
  return distance(landmarks[13], landmarks[14]) / distance(landmarks[78], landmarks[308]);
}

function matrixEntry(matrix, row, column) {
  const values = matrix?.data ?? matrix;
  if (!values) return null;
  if (Array.isArray(values[row])) return values[row][column];
  return values[column * 4 + row];
}

function getHeadPitch(matrix) {
  const r21 = matrixEntry(matrix, 2, 1);
  const r22 = matrixEntry(matrix, 2, 2);
  if (r21 == null || r22 == null) return null;
  return Math.atan2(r21, r22) * (180 / Math.PI);
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "{\"sessions\":[],\"events\":[]}");
  } catch {
    return { sessions: [], events: [] };
  }
}

function writeHistory(history) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  } catch {
    cameraStatus.textContent = "Monitoring live · browser storage is unavailable";
  }
}

function addEvent(type, value, details) {
  const history = readHistory();
  history.events.unshift({
    time: new Date().toLocaleString(),
    type,
    value: Number(value.toFixed(3)),
    details,
  });
  history.events = history.events.slice(0, 50);
  writeHistory(history);
  renderHistory();
}

function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}` : `${minutes}:${String(remainder).padStart(2, "0")}`;
}

function setMetric(id, value) {
  $(id).textContent = value;
}

function drawPreview(landmarks, values) {
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  // Flip only the camera pixels and landmark dots. Draw labels after restoring
  // the transform so the preview feels mirrored but the text reads normally.
  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, width, height);
  if (landmarks) {
    for (const index of [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]) {
      const point = landmarks[index];
      ctx.beginPath();
      ctx.arc(point.x * width, point.y * height, Math.max(2, width / 240), 0, 2 * Math.PI);
      ctx.fillStyle = "#65ed55";
      ctx.fill();
    }
  }
  ctx.restore();

  const lines = landmarks
    ? [
        `EAR: ${values.ear.toFixed(3)}  |  EYES: ${values.eyeStatus}`,
        `Closure: ${values.closedSeconds.toFixed(1)}s / ${CLOSED_EYE_SECONDS.toFixed(1)}s`,
        `Mouth: ${values.mouthRatio.toFixed(2)}  |  Yawn: ${values.yawnStatus}`,
        `Pitch: ${values.pitch == null ? "—" : `${values.pitch.toFixed(1)}°`}  |  ${values.headDown ? "HEAD DOWN" : "HEAD NORMAL"}`,
      ]
    : ["No face detected", "Move into view and face the camera"];
  ctx.font = `600 ${Math.max(16, width / 42)}px system-ui, sans-serif`;
  const lineHeight = Math.max(23, width / 31);
  lines.forEach((line, index) => {
    const y = 28 + index * lineHeight;
    const measured = ctx.measureText(line).width;
    ctx.fillStyle = "rgba(7, 10, 15, 0.68)";
    ctx.fillRect(10, y - lineHeight + 5, Math.min(width - 20, measured + 18), lineHeight);
    ctx.fillStyle = !landmarks ? "#ff7b7b" : index === 0 && values.drowsy ? "#ff626b" : "#edf4ff";
    ctx.fillText(line, 18, y);
  });
}

function beep() {
  try {
    if (!audioContext || audioContext.state !== "running") return;
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.frequency.value = 1200;
    gain.gain.value = 0.07;
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start();
    oscillator.stop(audioContext.currentTime + 0.35);
  } catch {
    // A blocked browser audio device does not interrupt camera monitoring.
  }
}

function updateMetrics(landmarks, matrix, now) {
  frameCount += 1;
  if (!landmarks) {
    earWindow = [];
    mouthWindow = [];
    closureStartedAt = null;
    alertedThisClosure = false;
    yawnStartedAt = null;
    countedThisYawn = false;
    setMetric("driver-status", "NO FACE");
    setMetric("eye-status", "WAITING");
    setMetric("ear-value", "—");
    setMetric("yawn-status", "WAITING");
    setMetric("head-status", "WAITING");
    drawPreview(null, {});
    return;
  }

  const ear = getEar(landmarks);
  faceFrameCount += 1;
  earWindow.push(ear);
  if (earWindow.length > 5) earWindow.shift();
  const smoothEar = average(earWindow);
  totalEar += smoothEar;
  minimumEar = minimumEar == null ? smoothEar : Math.min(minimumEar, smoothEar);
  const eyesClosed = smoothEar < EAR_THRESHOLD;
  if (eyesClosed) {
    closureStartedAt ??= now;
  } else {
    closureStartedAt = null;
    alertedThisClosure = false;
  }
  const closedSeconds = closureStartedAt == null ? 0 : (now - closureStartedAt) / 1000;
  const drowsy = closedSeconds >= CLOSED_EYE_SECONDS;
  if (drowsy && !alertedThisClosure) {
    alertCount += 1;
    alertedThisClosure = true;
    addEvent("Drowsiness", closedSeconds, "Prolonged eye closure");
    beep();
  }

  const mouthRatio = getMouthRatio(landmarks);
  mouthWindow.push(mouthRatio);
  if (mouthWindow.length > 5) mouthWindow.shift();
  const smoothMouth = average(mouthWindow);
  const mouthOpen = smoothMouth >= MOUTH_THRESHOLD;
  if (mouthOpen) {
    yawnStartedAt ??= now;
  } else {
    yawnStartedAt = null;
    countedThisYawn = false;
  }
  const yawnSeconds = yawnStartedAt == null ? 0 : (now - yawnStartedAt) / 1000;
  const newYawn = mouthOpen && yawnSeconds >= YAWN_HOLD_SECONDS && !countedThisYawn;
  if (newYawn) {
    yawnCount += 1;
    countedThisYawn = true;
    addEvent("Yawn", smoothMouth, "Sustained mouth opening");
  }

  const pitch = getHeadPitch(matrix);
  const headDown = pitch != null && pitch < HEAD_DOWN_DEGREES;
  const eyeStatus = eyesClosed ? "CLOSED" : "OPEN";
  const yawnStatus = mouthOpen ? "OPEN" : "NORMAL";
  setMetric("driver-status", drowsy ? "DROWSY" : "ALERT");
  setMetric("eye-status", eyeStatus);
  setMetric("ear-value", smoothEar.toFixed(3));
  setMetric("alert-count", String(alertCount));
  setMetric("yawn-count", String(yawnCount));
  setMetric("yawn-status", yawnStatus);
  setMetric("head-status", pitch == null ? "—" : headDown ? "DOWN" : "Normal");
  $("camera-badge").textContent = drowsy ? "DROWSY" : headDown ? "HEAD DOWN" : "ALERT";
  $("camera-badge").className = `camera-badge ${drowsy ? "drowsy" : "live"}`;
  drawPreview(landmarks, { ear: smoothEar, eyeStatus, closedSeconds, mouthRatio: smoothMouth, yawnStatus, pitch, headDown, drowsy });
}

function renderHistory() {
  const history = readHistory();
  const sessionsList = $("sessions-list");
  const eventsList = $("events-list");
  sessionsList.replaceChildren();
  eventsList.replaceChildren();

  if (!history.sessions.length) {
    sessionsList.className = "empty-state";
    sessionsList.textContent = "No sessions saved on this device yet.";
  } else {
    sessionsList.className = "table-wrap";
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th>Started</th><th>Duration</th><th>Alerts</th><th>Yawns</th><th>Frames</th><th>Average EAR</th></tr></thead>";
    const body = document.createElement("tbody");
    for (const session of history.sessions.slice(0, 20)) {
      const row = document.createElement("tr");
      for (const value of [session.started, formatDuration(session.duration), session.alerts, session.yawns, session.frames, session.averageEar == null ? "—" : session.averageEar.toFixed(3)]) {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.append(cell);
      }
      body.append(row);
    }
    table.append(body);
    sessionsList.append(table);
  }

  if (!history.events.length) {
    eventsList.className = "empty-state";
    eventsList.textContent = "No alert or yawn events recorded yet.";
  } else {
    eventsList.className = "table-wrap";
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th>Time</th><th>Event</th><th>Value</th><th>Details</th></tr></thead>";
    const body = document.createElement("tbody");
    for (const event of history.events.slice(0, 25)) {
      const row = document.createElement("tr");
      for (const value of [event.time, event.type, event.value, event.details]) {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.append(cell);
      }
      body.append(row);
    }
    table.append(body);
    eventsList.append(table);
  }
}

async function loadLandmarker() {
  const { FaceLandmarker } = await import(TASKS_URL);
  let lastError = null;
  for (const delegate of ["GPU", "CPU"]) {
    try {
      return await FaceLandmarker.createFromOptions({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.45,
        minFacePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error("Could not initialize the face landmark model.");
}

async function startMonitoring() {
  startButton.disabled = true;
  errorMessage.hidden = true;
  cameraStatus.textContent = "Loading face model…";
  try {
    landmarker = await loadLandmarker();
    cameraStatus.textContent = "Requesting camera access…";
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    audioContext = window.AudioContext ? new AudioContext() : null;
    if (audioContext?.state === "suspended") await audioContext.resume();

    sessionStartedAt = Date.now();
    frameCount = 0;
    faceFrameCount = 0;
    alertCount = 0;
    yawnCount = 0;
    totalEar = 0;
    minimumEar = null;
    earWindow = [];
    mouthWindow = [];
    closureStartedAt = null;
    alertedThisClosure = false;
    yawnStartedAt = null;
    countedThisYawn = false;
    previousVideoTime = -1;
    lastInferenceTime = 0;

    $("camera-placeholder").hidden = true;
    $("camera-badge").textContent = "LOADING";
    $("camera-badge").className = "camera-badge";
    $("connection-pill").textContent = "Camera live";
    $("connection-pill").className = "pill pill-live";
    $("driver-status").textContent = "WAITING";
    $("eye-status").textContent = "WAITING";
    $("yawn-status").textContent = "WAITING";
    $("head-status").textContent = "WAITING";
    cameraStatus.textContent = "Camera live · frames stay in this browser";
    stopButton.disabled = false;
    startButton.hidden = true;
    renderLoop();
  } catch (error) {
    stopTracks();
    landmarker?.close?.();
    landmarker = null;
    startButton.disabled = false;
    cameraStatus.textContent = "Camera stopped";
    errorMessage.textContent = `Could not start monitoring: ${error.message}. Check browser camera permission and try again.`;
    errorMessage.hidden = false;
  }
}

function stopTracks() {
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
  }
  stream = null;
  video.srcObject = null;
}

function stopMonitoring() {
  if (animationHandle) cancelAnimationFrame(animationHandle);
  animationHandle = null;
  const duration = sessionStartedAt ? (Date.now() - sessionStartedAt) / 1000 : 0;
  if (sessionStartedAt) {
    const history = readHistory();
    history.sessions.unshift({
      started: new Date(sessionStartedAt).toLocaleString(),
      duration,
      alerts: alertCount,
      yawns: yawnCount,
      frames: frameCount,
      averageEar: faceFrameCount ? totalEar / faceFrameCount : null,
    });
    history.sessions = history.sessions.slice(0, 20);
    writeHistory(history);
  }
  sessionStartedAt = 0;
  stopTracks();
  landmarker?.close?.();
  landmarker = null;
  audioContext?.close?.();
  audioContext = null;
  $("camera-placeholder").hidden = false;
  $("camera-badge").textContent = "WAITING";
  $("camera-badge").className = "camera-badge";
  $("connection-pill").textContent = "Camera stopped";
  $("connection-pill").className = "pill pill-idle";
  cameraStatus.textContent = "Camera stopped";
  startButton.hidden = false;
  startButton.disabled = false;
  stopButton.disabled = true;
  setMetric("driver-status", "WAITING");
  setMetric("eye-status", "WAITING");
  setMetric("ear-value", "—");
  setMetric("duration", "0:00");
  setMetric("alert-count", "0");
  setMetric("yawn-count", "0");
  setMetric("yawn-status", "WAITING");
  setMetric("head-status", "WAITING");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  renderHistory();
}

function renderLoop() {
  if (!stream || !landmarker) return;
  const now = performance.now();
  if (video.readyState >= 2 && video.currentTime !== previousVideoTime && now - lastInferenceTime >= 90) {
    previousVideoTime = video.currentTime;
    lastInferenceTime = now;
    try {
      const result = landmarker.detectForVideo(video, now);
      const landmarks = result.faceLandmarks?.[0] || null;
      const matrix = result.facialTransformationMatrixes?.[0] || null;
      updateMetrics(landmarks, matrix, now);
      setMetric("duration", formatDuration((Date.now() - sessionStartedAt) / 1000));
    } catch (error) {
      errorMessage.textContent = `Frame processing failed: ${error.message}`;
      errorMessage.hidden = false;
    }
  }
  animationHandle = requestAnimationFrame(renderLoop);
}

startButton.addEventListener("click", startMonitoring);
stopButton.addEventListener("click", stopMonitoring);
renderHistory();
