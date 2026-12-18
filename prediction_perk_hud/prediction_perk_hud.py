"""
PredictionPerkHUD - Streamlabs roulette overlay (Flask + Socket.IO + mss + OpenCV).

PyInstaller notes baked in:
  * async_mode="threading" + simple-websocket instead of eventlet. eventlet is
    unmaintained, needs monkey-patching (breaks mss/cv2 threads) and is the
    #1 cause of frozen-exe websocket crashes.
  * mss instance created INSIDE the capture thread (mss on Windows is
    thread-local; sharing it across threads raises "_thread._local ... srcdc").
  * stdout/stderr guarded for windowed builds (sys.stdout can be None).
  * config.json lives next to the .exe, auto-created on first run.
"""
import os
import sys
import json
import time
import socket
import logging
import threading
import multiprocessing
from queue import Queue, Empty

# ---- frozen-app guards (must run before heavy imports) ---------------------
FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))

if sys.stdout is None or sys.stderr is None:  # --noconsole build
    _log = open(os.path.join(APP_DIR, "PredictionPerkHUD.log"), "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

import numpy as np
import cv2
import mss
from flask import Flask, render_template_string
from flask_socketio import SocketIO
# Explicit import so PyInstaller always bundles the threading driver.
import engineio.async_drivers.threading  # noqa: F401
import simple_websocket  # noqa: F401

# ---- config ----------------------------------------------------------------
DEFAULT_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "perk_level": "gold",
    "capture_bbox": {"top": 150, "left": 150, "width": 800, "height": 800},
    "show_monitor": True,
    "emit_hz": 30,
}
CONFIG_PATH = os.path.join(APP_DIR, "config.json")


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            print(f"[!] config.json unreadable ({e}); using defaults")
    else:
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2)
        except OSError:
            pass
    return cfg


# ---- physics ---------------------------------------------------------------
NUM_POCKETS = 37
TRACK_R = 0.38
DROP_SPEED = 1.2
PERK_LEAD_S = 1.5

WHEEL_ORDER = [0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10, 5,
               24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26]
TWO_PI = 2 * np.pi


class BallKalmanFilter:
    def __init__(self, init_theta):
        self.x = np.array([[init_theta], [12.0], [-0.9]], dtype=np.float32)
        self.P = np.eye(3, dtype=np.float32) * 1.0
        self.Q = np.diag([0.001, 0.05, 0.01]).astype(np.float32)
        self.R = np.array([[0.005]], dtype=np.float32)
        self.H = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    def update(self, z_theta, dt):
        if dt <= 0:
            return
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]], dtype=np.float32)
        self.x = F @ self.x
        self.x[0, 0] %= TWO_PI
        self.P = F @ self.P @ F.T + self.Q
        diff = (z_theta - self.x[0, 0] + np.pi) % TWO_PI - np.pi
        y = np.array([[diff]], dtype=np.float32)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[0, 0] %= TWO_PI
        self.P = ((np.eye(3, dtype=np.float32) - K @ self.H) @ self.P).astype(np.float32)

    @property
    def theta(self): return float(self.x[0, 0])
    @property
    def v(self): return float(self.x[1, 0] * TRACK_R)
    @property
    def decel(self): return float(-self.x[2, 0] * TRACK_R)


class LivePhysicsPredictor:
    def __init__(self, perk_level="gold"):
        self.level = perk_level
        self.rng = np.random.default_rng()
        self.tracked_balls = {}
        self.next_ball_id = 1
        self.wheel_angle = 0.0
        self.wheel_rpm = 15.0
        self.prev_wheel_sample = None

    def update_wheel(self, frame, center, r_wheel, dt):
        if dt <= 0:
            return
        h, w = frame.shape[:2]
        r_sample = int(r_wheel * 0.78)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        angles = np.linspace(0, TWO_PI, 360, endpoint=False)
        xs = np.clip((center[0] + r_sample * np.cos(angles)).astype(np.int32), 0, w - 1)
        ys = np.clip((center[1] + r_sample * np.sin(angles)).astype(np.int32), 0, h - 1)
        profile = gray[ys, xs].astype(np.float32)

        if self.prev_wheel_sample is not None:
            corr = np.correlate(profile - profile.mean(),
                                self.prev_wheel_sample - self.prev_wheel_sample.mean(), mode="same")
            shift = int(np.argmax(corr)) - len(corr) // 2
            angular_shift = (shift / 360.0) * TWO_PI
            self.wheel_angle = (self.wheel_angle + angular_shift) % TWO_PI
            measured_rpm = abs(angular_shift / dt) * 60.0 / TWO_PI
            if 5.0 <= measured_rpm <= 45.0:
                self.wheel_rpm = 0.95 * self.wheel_rpm + 0.05 * measured_rpm
        self.prev_wheel_sample = profile

    def track_balls(self, ball_detections, dt):
        updated = {}
        for det in ball_detections:
            det_theta = det["theta"]
            best_id, best_dist = None, float("inf")
            for b_id, kf in self.tracked_balls.items():
                if b_id in updated:
                    continue
                pred = (kf.theta + kf.x[1, 0] * dt) % TWO_PI
                d = abs((det_theta - pred + np.pi) % TWO_PI - np.pi)
                if d < 0.4 and d < best_dist:
                    best_dist, best_id = d, b_id
            if best_id is not None:
                kf = self.tracked_balls[best_id]
                kf.update(det_theta, dt)
                updated[best_id] = kf
            else:
                updated[self.next_ball_id] = BallKalmanFilter(det_theta)
                self.next_ball_id += 1
        self.tracked_balls = updated

    def make_predictions(self):
        out = []
        if self.level == "gold":
            zone_size, noise, use_scatter = 3, 0.7, True
        elif self.level == "silver":
            zone_size, noise, use_scatter = 5, 1.5, False
        else:
            zone_size, noise, use_scatter = 5, 4.0, False

        for b_id, kf in sorted(self.tracked_balls.items()):
            v = kf.v
            decel = kf.decel if kf.decel > 0.1 else 0.35
            if v <= DROP_SPEED:
                continue
            t_drop = (v - DROP_SPEED) / decel
            ball_ang = kf.theta + (v * t_drop - 0.5 * decel * t_drop ** 2) / TRACK_R
            wheel_ang = self.wheel_angle + (self.wheel_rpm * TWO_PI / 60.0) * t_drop
            rel = (ball_ang - wheel_ang) % TWO_PI
            raw_idx = int((rel / TWO_PI) * NUM_POCKETS) % NUM_POCKETS

            scatter = int(self.rng.normal(0, 1.0)) if use_scatter else 0
            idx = (raw_idx + scatter + int(np.round(self.rng.normal(0, noise)))) % NUM_POCKETS
            half = zone_size // 2
            out.append({
                "id": int(b_id),
                "t_drop": round(float(t_drop), 2),
                "speed": round(float(v), 2),
                "lock_status": "LOCK" if t_drop <= PERK_LEAD_S else "PREDICTING",
                "confidence": int(max(10, min(98, 98 - t_drop * 10 - noise * 8))),
                "target_pockets": [WHEEL_ORDER[(idx + k) % NUM_POCKETS] for k in range(-half, half + 1)],
                "center_pocket": WHEEL_ORDER[idx],
            })
        return out


# ---- capture ---------------------------------------------------------------
class AsyncCapture:
    def __init__(self, bbox):
        self.bbox = {k: int(v) for k, v in bbox.items()}
        self.frame_queue = Queue(maxsize=2)
        self.running = True
        self.error = None
        self.thread = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        self.thread.start()

    def _capture_loop(self):
        try:
            with mss.mss() as sct:  # created in THIS thread (Windows requirement)
                while self.running:
                    t0 = time.perf_counter()
                    img = np.asarray(sct.grab(self.bbox))
                    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except Empty:
                            pass
                    self.frame_queue.put((frame, time.perf_counter()))
                    time.sleep(max(0.001, 0.0166 - (time.perf_counter() - t0)))
        except Exception as e:
            self.error = e
            print(f"[!] Capture thread died: {e}")

    def stop(self):
        self.running = False


# ---- web server ------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(16).hex()
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

OVERLAY_HTML = r"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Streamlabs Live Prediction Perk Overlay</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.5/socket.io.min.js"></script>
    <style>
        body { margin: 0; padding: 0; background: transparent; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; color: #fff; overflow: hidden; }
        #hud { position: absolute; top: 15px; right: 15px; width: 320px; background: rgba(8, 12, 24, 0.9); border: 2px solid #ffaa00; border-radius: 10px; padding: 12px; box-shadow: 0 0 15px rgba(255, 170, 0, 0.4); backdrop-filter: blur(8px); }
        .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255, 170, 0, 0.3); padding-bottom: 6px; margin-bottom: 10px; }
        .title { font-size: 11px; font-weight: 800; letter-spacing: 1.2px; color: #ffaa00; text-transform: uppercase; }
        .badge { background: linear-gradient(135deg, #ffd000, #ff7700); color: #000; font-size: 9px; font-weight: 900; padding: 2px 6px; border-radius: 3px; }
        .meta { display: flex; justify-content: space-between; font-size: 10px; color: #00ffcc; margin-bottom: 8px; }
        .card { background: rgba(255, 255, 255, 0.04); border-left: 3px solid #00d2ff; border-radius: 5px; padding: 8px; margin-bottom: 6px; transition: all 0.2s ease; }
        .card.locked { border-left-color: #ffd000; background: rgba(255, 170, 0, 0.08); box-shadow: 0 0 8px rgba(255, 170, 0, 0.2); }
        .card-top { display: flex; justify-content: space-between; font-size: 10px; color: #ccc; margin-bottom: 4px; }
        .b-name { font-weight: bold; color: #fff; }
        .status-pill { font-size: 8px; font-weight: bold; padding: 1px 4px; border-radius: 2px; background: #00d2ff; color: #000; }
        .card.locked .status-pill { background: #ffd000; animation: blink 1s infinite alternate; }
        .zone { display: flex; gap: 5px; align-items: center; }
        .pocket { background: #141824; border: 1px solid rgba(255, 255, 255, 0.2); border-radius: 4px; padding: 3px 6px; font-size: 12px; font-weight: bold; min-width: 18px; text-align: center; }
        .pocket.center { background: #ffaa00; color: #000; border-color: #fff; transform: scale(1.08); }
        .conf-bar-bg { height: 3px; background: rgba(255, 255, 255, 0.1); border-radius: 2px; margin-top: 6px; overflow: hidden; }
        .conf-bar { height: 100%; background: #00ffcc; transition: width 0.1s linear; }
        .card.locked .conf-bar { background: #ffd000; }
        @keyframes blink { 0% { opacity: 0.6; } 100% { opacity: 1; } }
    </style>
</head>
<body>
    <div id="hud">
        <div class="header">
            <span class="title">Prediction Perk System</span>
            <span class="badge">{{ level|upper }} LEVEL</span>
        </div>
        <div class="meta">
            <span>● PHYSICS ENGINE: ACTIVE</span>
            <span id="rpm">WHEEL: -- RPM</span>
        </div>
        <div id="balls-container">
            <div style="color: #666; font-size: 11px; text-align: center; padding: 15px;">Waiting for Streamlabs broadcast feed...</div>
        </div>
    </div>
    <script>
        const socket = io({ transports: ['websocket', 'polling'] });
        const container = document.getElementById('balls-container');
        const rpmEl = document.getElementById('rpm');
        socket.on('update_hud', (data) => {
            rpmEl.innerText = `WHEEL: ${data.wheel_rpm} RPM`;
            if (data.balls.length === 0) {
                container.innerHTML = '<div style="color: #666; font-size: 11px; text-align: center; padding: 15px;">No balls detected on track</div>';
                return;
            }
            container.innerHTML = data.balls.map(b => `
                <div class="card ${b.lock_status === 'LOCK' ? 'locked' : ''}">
                    <div class="card-top">
                        <span class="b-name">BALL #${b.id}</span>
                        <span>v: ${b.speed} m/s | Drop: ${b.t_drop}s</span>
                        <span class="status-pill">${b.lock_status}</span>
                    </div>
                    <div class="zone">
                        ${b.target_pockets.map(p => `<div class="pocket ${p === b.center_pocket ? 'center' : ''}">${p}</div>`).join('')}
                        <span style="font-size: 9px; color: #ffaa00; margin-left: auto;">TARGET ZONE</span>
                    </div>
                    <div class="conf-bar-bg"><div class="conf-bar" style="width: ${b.confidence}%"></div></div>
                </div>
            `).join('');
        });
    </script>
</body>
</html>
"""

CFG = {}


@app.route("/")
def index():
    return render_template_string(OVERLAY_HTML, level=CFG.get("perk_level", "gold"))


@app.route("/health")
def health():
    return {"ok": True}


def pause_exit():
    if FROZEN:
        try:
            input("Press Enter to exit...")
        except (EOFError, RuntimeError):
            pass


def port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def run_server(host, port):
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        socketio.run(app, host=host, port=port, debug=False, use_reloader=False,
                     log_output=False, allow_unsafe_werkzeug=True)
    except Exception as e:
        print(f"[!] Web server failed: {e}")


# ---- main loop -------------------------------------------------------------
def main():
    global CFG
    CFG = load_config()
    port = int(CFG["port"])
    if not port_free(port):
        print(f"[!] Port {port} busy. Edit 'port' in {CONFIG_PATH}.")
        pause_exit()
        return

    print(f"[+] Prediction Perk Server: http://localhost:{port}")
    print("[+] Streamlabs Browser Source -> Width 350, Height 400")
    print(f"[+] Config: {CONFIG_PATH}")
    print("[+] Press 'q' in monitor window (or Ctrl+C) to quit.")

    threading.Thread(target=run_server, args=(CFG["host"], port), name="web", daemon=True).start()

    capture = AsyncCapture(CFG["capture_bbox"])
    predictor = LivePhysicsPredictor(perk_level=CFG["perk_level"])
    show_monitor = bool(CFG["show_monitor"])
    emit_interval = 1.0 / max(1, int(CFG["emit_hz"]))

    wheel_center = wheel_radius = None
    last_time = None
    last_emit = 0.0
    win = "Live Calibration & State Monitor"

    try:
        while True:
            if capture.error is not None:
                raise RuntimeError(f"capture failed: {capture.error}")
            try:
                frame, ts = capture.frame_queue.get(timeout=0.5)
            except Empty:
                continue

            dt = 0.0 if last_time is None else ts - last_time
            last_time = ts

            if wheel_center is None:
                gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
                circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=300,
                                           param1=100, param2=50, minRadius=150, maxRadius=380)
                if circles is not None:
                    c = np.round(circles[0, 0]).astype(int)
                    wheel_center = (int(c[0]), int(c[1]))
                    wheel_radius = int(c[2])
                    print(f"[+] Wheel locked: center={wheel_center} r={wheel_radius}")
                elif show_monitor:
                    cv2.imshow(win, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                continue

            predictor.update_wheel(frame, wheel_center, wheel_radius, dt)

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([0, 0, 205]), np.array([180, 45, 255]))
            track = np.zeros_like(mask)
            cv2.circle(track, wheel_center, int(wheel_radius * 1.05), 255, -1)
            cv2.circle(track, wheel_center, int(wheel_radius * 0.72), 0, -1)
            mask = cv2.bitwise_and(mask, track)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detections = []
            for cnt in contours:
                if 12 < cv2.contourArea(cnt) < 250:
                    (x, y), _ = cv2.minEnclosingCircle(cnt)
                    theta = float(np.arctan2(y - wheel_center[1], x - wheel_center[0]) % TWO_PI)
                    detections.append({"theta": theta, "pos": (int(x), int(y))})

            predictor.track_balls(detections, dt)

            now = time.perf_counter()
            if now - last_emit >= emit_interval:
                last_emit = now
                socketio.emit("update_hud", {
                    "wheel_rpm": round(float(predictor.wheel_rpm), 1),
                    "balls": predictor.make_predictions(),
                })

            if show_monitor:
                for d in detections:
                    cv2.circle(frame, d["pos"], 8, (0, 215, 255), 2)
                cv2.circle(frame, wheel_center, wheel_radius, (0, 255, 0), 1)
                cv2.imshow(win, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[!] Fatal: {e}")
        pause_exit()
    finally:
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
