"""
PredictionPerkHUD - Streamlabs roulette overlay (Flask + Socket.IO + mss + OpenCV).

Controls (Monitor window):
  R            drag a new capture area (full-screen picker)
  Arrow keys   move capture area (hold Shift-free; 10 px steps)
  + / -        grow / shrink capture area
  C            manual calibration: click wheel CENTER, ball-track RIM, then the green 0 pocket
  A            auto-detect wheel again
  Q / Esc      quit (settings are saved to config.json)

Engine (deterministic, no injected randomness):
  * Ball: 3-state Kalman filter (angle, angular speed, angular decel) on unwrapped angle.
  * Wheel: absolute angle from the green 0 pocket, speed from an alpha-beta filter.
  * Drop: ball leaves the track when its speed falls to drop_rev_per_s.
  * Pocket = pocket under the ball at drop time (+ optional bounce offset you tune).
  * "Spread" = model uncertainty in pockets, propagated from the filter. It is NOT a hit rate.

PyInstaller notes:
  * async_mode="threading" + simple-websocket (no eventlet).
  * mss created inside the capture thread (Windows thread-local DCs).
  * stdout/stderr guarded for windowed builds.
"""
import os
import sys
import json
import math
import time
import socket
import logging
import threading
import multiprocessing
from queue import Queue, Empty

FROZEN = getattr(sys, "frozen", False)
APP_DIR = os.path.dirname(sys.executable) if FROZEN else os.path.dirname(os.path.abspath(__file__))

if sys.stdout is None or sys.stderr is None:
    _log = open(os.path.join(APP_DIR, "PredictionPerkHUD.log"), "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

import numpy as np
import cv2
import mss
from flask import Flask, render_template_string
from flask_socketio import SocketIO
import engineio.async_drivers.threading  # noqa: F401
import simple_websocket  # noqa: F401

TWO_PI = 2 * math.pi
NUM_POCKETS = 37
POCKET_STEP = TWO_PI / NUM_POCKETS
WHEEL_ORDER = [0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10, 5,
               24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26]
RED = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "host": "0.0.0.0",
    "port": 5000,
    "perk_level": "gold",            # gold=3 pockets, silver=5, bronze=7 (zone width only)
    "monitor": 1,
    "capture_bbox": {"top": 150, "left": 150, "width": 800, "height": 800},
    "show_monitor": True,
    "emit_hz": 30,
    # calibration (filled by auto / manual calibration; fractions of track radius)
    "calib": None,
    "track_inner": 0.82,             # ball track annulus, fraction of rim radius
    "track_outer": 1.02,
    "pocket_ring": 0.66,             # radius of pocket ring where the green 0 sits
    # detection tuning (also live-editable via the Tuning window)
    "ball_v_min": 200,               # ball brightness (HSV V)
    "ball_s_max": 60,                # ball saturation max (white/silver)
    "motion_thr": 18,                # frame-difference threshold
    "zero_h_lo": 40, "zero_h_hi": 90, "zero_s_min": 80, "zero_v_min": 50,
    # physics
    "numbering_clockwise": True,     # on screen, going clockwise from 0 you read 32,15,19...
    "drop_rev_per_s": 0.55,          # ball speed when it leaves the track
    "default_decel": 0.45,           # rad/s^2 fallback until filter learns it
    "bounce_offset_pockets": 0,      # tune from your own logged results
    "lock_lead_s": 1.5,
    "min_track_hits": 12,
}
CONFIG_PATH = os.path.join(APP_DIR, "config.json")


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            print(f"[!] config.json unreadable ({e}); using defaults")
    save_config(cfg)
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


def wrap_pi(a):
    return (a + math.pi) % TWO_PI - math.pi


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
class BallKF:
    """State: unwrapped angle (rad), angular speed (rad/s), angular accel (rad/s^2)."""

    def __init__(self, z, t):
        self.x = np.array([z, 0.0, 0.0])
        self.P = np.diag([0.01, 400.0, 25.0])
        self.r = 0.02 ** 2
        self.q = 0.0005
        self.hits = 1
        self.last_seen = t

    def predict(self, dt):
        F = np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]])
        q = self.q
        Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                          [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                          [dt ** 3 / 6, dt ** 2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def gate(self):
        return max(0.35, 4.0 * math.sqrt(self.P[0, 0] + self.r))

    def innovation(self, z_wrapped):
        return wrap_pi(z_wrapped - self.x[0])

    def update(self, y, t):
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, self.P[0, :])
        self.hits += 1
        self.last_seen = t

    @property
    def theta(self): return self.x[0] % TWO_PI


class WheelAB:
    """Wheel angle/speed from a rolling least-squares fit of the unwrapped green-zero angle."""

    WINDOW_S = 3.0

    def __init__(self):
        self.theta = None
        self.omega = 0.0
        self.hits = 0
        self._hist = []      # (t, unwrapped angle)
        self._t = None

    def step(self, z, dt, t):
        if self.theta is not None:
            self.theta += self.omega * dt
        self._t = t
        if z is None:
            return
        if not self._hist:
            self._hist.append((t, z))
            self.theta, self.hits = z, 1
            return
        pred = self.theta
        uz = pred + wrap_pi(z - pred)
        if self.hits >= 5 and abs(uz - pred) > 0.6:
            return  # outlier
        self._hist.append((t, uz))
        while self._hist and t - self._hist[0][0] > self.WINDOW_S:
            self._hist.pop(0)
        self.hits += 1
        if len(self._hist) >= 3:
            ts = np.array([h[0] for h in self._hist]) - t
            zs = np.array([h[1] for h in self._hist])
            slope, icpt = np.polyfit(ts, zs, 1)
            self.omega, self.theta = float(slope), float(icpt)
        else:
            self.theta = uz

    @property
    def ok(self): return self.theta is not None and self.hits >= 5


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.calib = cfg.get("calib")  # {"cx","cy","r"} in capture-area pixels
        self.reset_tracking()

    def reset_tracking(self):
        self.ball = None
        self.wheel = WheelAB()
        self.prev_gray = None
        self.last_t = None
        self.detections = []
        self.zero_pt = None
        self.last_pred = None
        self.status = "UNCALIBRATED" if not self.calib else "SEARCHING"

    def set_calib(self, cx, cy, r, pocket_ring=None):
        self.calib = {"cx": int(cx), "cy": int(cy), "r": int(r)}
        self.cfg["calib"] = self.calib
        if pocket_ring is not None:
            self.cfg["pocket_ring"] = float(pocket_ring)
        self.reset_tracking()

    def auto_calibrate(self, frame):
        h, w = frame.shape[:2]
        m = min(h, w)
        gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=m,
                                   param1=100, param2=45,
                                   minRadius=int(m * 0.25), maxRadius=int(m * 0.52))
        if circles is None:
            return False
        c = np.round(circles[0, 0]).astype(int)
        self.set_calib(c[0], c[1], c[2])
        print(f"[+] Auto-calibrated: center=({c[0]},{c[1]}) r={c[2]}")
        return True

    def _annulus(self, shape, r_in, r_out):
        m = np.zeros(shape[:2], np.uint8)
        c = (self.calib["cx"], self.calib["cy"])
        cv2.circle(m, c, int(r_out), 255, -1)
        cv2.circle(m, c, int(r_in), 0, -1)
        return m

    def _find_zero(self, hsv):
        cfg, R = self.cfg, self.calib["r"]
        pr = cfg["pocket_ring"] * R
        mask = cv2.inRange(hsv, (cfg["zero_h_lo"], cfg["zero_s_min"], cfg["zero_v_min"]),
                           (cfg["zero_h_hi"], 255, 255))
        mask = cv2.bitwise_and(mask, self._annulus(hsv.shape, pr - 0.10 * R, pr + 0.10 * R))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < (0.02 * R) ** 2:
            return None
        M = cv2.moments(cnt)
        x, y = M["m10"] / M["m00"], M["m01"] / M["m00"]
        self.zero_pt = (int(x), int(y))
        return math.atan2(y - self.calib["cy"], x - self.calib["cx"]) % TWO_PI

    def _detect_ball(self, hsv, gray):
        cfg, R = self.cfg, self.calib["r"]
        cx, cy = self.calib["cx"], self.calib["cy"]
        bright = cv2.inRange(hsv, (0, 0, cfg["ball_v_min"]), (180, cfg["ball_s_max"], 255))
        track = self._annulus(hsv.shape, cfg["track_inner"] * R, cfg["track_outer"] * R)
        mask = cv2.bitwise_and(bright, track)
        if self.prev_gray is not None:
            motion = cv2.threshold(cv2.absdiff(gray, self.prev_gray), cfg["motion_thr"], 255,
                                   cv2.THRESH_BINARY)[1]
            motion = cv2.dilate(motion, None, iterations=2)
            mask = cv2.bitwise_and(mask, motion)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        a_min, a_max = math.pi * (0.008 * R) ** 2, math.pi * (0.07 * R) ** 2
        out = []
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if not (a_min < area < a_max):
                continue
            (x, y), rad = cv2.minEnclosingCircle(cnt)
            fill = area / (math.pi * rad * rad + 1e-6)
            if fill < 0.35:
                continue
            out.append({"theta": math.atan2(y - cy, x - cx) % TWO_PI,
                        "pos": (int(x), int(y)), "score": area * fill})
        return out

    def process(self, frame, t):
        if not self.calib:
            self.status = "UNCALIBRATED"
            return None
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        self.wheel.step(self._find_zero(hsv), dt, t)
        self.detections = self._detect_ball(hsv, gray)
        self.prev_gray = gray

        # --- single-ball association ---
        if self.ball is not None and dt > 0:
            self.ball.predict(dt)
        best, best_y = None, None
        if self.ball is not None:
            g = self.ball.gate()
            for d in self.detections:
                y = self.ball.innovation(d["theta"])
                if abs(y) < g and (best is None or abs(y) < abs(best_y)):
                    best, best_y = d, y
            if best is not None:
                self.ball.update(best_y, t)
            elif t - self.ball.last_seen > 0.5:
                self.ball = None
        if self.ball is None and self.detections:
            d = max(self.detections, key=lambda d: d["score"])
            self.ball = BallKF(d["theta"], t)

        self.last_pred = self._predict()
        return self.last_pred

    def _predict(self):
        cfg = self.cfg
        if not self.wheel.ok:
            self.status = "NO ZERO REF"
            return None
        if self.ball is None:
            self.status = "NO BALL"
            return None
        b = self.ball
        if b.hits < cfg["min_track_hits"]:
            self.status = "ACQUIRING"
            return None
        w, a = float(b.x[1]), float(b.x[2])
        s = 1.0 if w >= 0 else -1.0
        spd = abs(w)
        dec = -s * a
        if dec < 0.05:
            dec = cfg["default_decel"]
        w_drop = TWO_PI * cfg["drop_rev_per_s"]
        if spd <= w_drop:
            self.status = "DROPPED"
            return None
        t_drop = (spd - w_drop) / dec
        travel = s * (spd * t_drop - 0.5 * dec * t_drop ** 2)
        ball_ang = b.x[0] + travel
        zero_ang = self.wheel.theta + self.wheel.omega * t_drop
        rel = (ball_ang - zero_ang) % TWO_PI
        if not cfg["numbering_clockwise"]:
            rel = (-rel) % TWO_PI
        idx_f = rel / POCKET_STEP
        # bounce offset applied in the direction the ball moves relative to the wheel
        rel_dir = 1 if (w - self.wheel.omega) >= 0 else -1
        if not cfg["numbering_clockwise"]:
            rel_dir = -rel_dir
        idx = int(round(idx_f + rel_dir * cfg["bounce_offset_pockets"])) % NUM_POCKETS

        # uncertainty propagated from the filter covariance (model only)
        P = b.P
        var = (t_drop ** 2) * P[1, 1] + (0.5 * t_drop ** 2) ** 2 * P[2, 2] + P[0, 0]
        spread = math.sqrt(max(var, 0.0)) / POCKET_STEP

        zone = {"gold": 3, "silver": 5}.get(cfg["perk_level"], 7)
        half = zone // 2
        self.status = "LOCK" if t_drop <= cfg["lock_lead_s"] else "PREDICTING"
        return {
            "id": 1,
            "t_drop": round(t_drop, 2),
            "ball_rps": round(spd / TWO_PI, 2),
            "decel": round(dec, 3),
            "lock_status": self.status,
            "spread": round(spread, 1),
            "quality": int(max(0, min(100, 100 - spread * 10))),
            "target_pockets": [WHEEL_ORDER[(idx + k) % NUM_POCKETS] for k in range(-half, half + 1)],
            "center_pocket": WHEEL_ORDER[idx],
            "drop_angle": float(ball_ang % TWO_PI),
        }

    def hud_payload(self):
        return {
            "status": self.status,
            "wheel_rpm": round(abs(self.wheel.omega) * 60 / TWO_PI, 1),
            "balls": [self.last_pred] if self.last_pred else [],
        }

    # --- drawing for the monitor window ---
    def draw(self, frame):
        if not self.calib:
            return frame
        cfg, c, R = self.cfg, (self.calib["cx"], self.calib["cy"]), self.calib["r"]
        cv2.circle(frame, c, R, (0, 255, 0), 1)
        cv2.circle(frame, c, int(cfg["track_inner"] * R), (0, 160, 0), 1)
        cv2.circle(frame, c, int(cfg["track_outer"] * R), (0, 160, 0), 1)
        cv2.circle(frame, c, int(cfg["pocket_ring"] * R), (255, 160, 0), 1)
        cv2.drawMarker(frame, c, (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
        if self.zero_pt:
            cv2.circle(frame, self.zero_pt, 9, (0, 255, 0), 2)
            cv2.putText(frame, "0", (self.zero_pt[0] + 10, self.zero_pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for d in self.detections:
            cv2.circle(frame, d["pos"], 8, (0, 215, 255), 1)
        if self.ball is not None:
            th = self.ball.theta
            rr = 0.92 * R
            p = (int(c[0] + rr * math.cos(th)), int(c[1] + rr * math.sin(th)))
            cv2.circle(frame, p, 11, (0, 0, 255), 2)
        if self.last_pred:
            a = self.last_pred["drop_angle"]
            rr = cfg["pocket_ring"] * R
            p = (int(c[0] + rr * math.cos(a)), int(c[1] + rr * math.sin(a)))
            cv2.line(frame, c, p, (255, 0, 255), 1)
            cv2.circle(frame, p, 7, (255, 0, 255), -1)
        return frame


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
class AsyncCapture:
    def __init__(self, bbox):
        self._bbox = {k: int(v) for k, v in bbox.items()}
        self._lock = threading.Lock()
        self.frame_queue = Queue(maxsize=2)
        self.running = True
        self.error = None
        self.thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self.thread.start()

    def set_bbox(self, bbox):
        with self._lock:
            self._bbox = {k: int(v) for k, v in bbox.items()}
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break

    def _loop(self):
        try:
            with mss.mss() as sct:
                while self.running:
                    t0 = time.perf_counter()
                    with self._lock:
                        bbox = dict(self._bbox)
                    frame = cv2.cvtColor(np.asarray(sct.grab(bbox)), cv2.COLOR_BGRA2BGR)
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except Empty:
                            pass
                    self.frame_queue.put((frame, time.perf_counter(), bbox))
                    time.sleep(max(0.001, 0.0166 - (time.perf_counter() - t0)))
        except Exception as e:
            self.error = e
            print(f"[!] Capture thread died: {e}")

    def stop(self):
        self.running = False


def pick_region(cfg):
    """Full-screen screenshot; user drags a box. Returns bbox or None."""
    with mss.mss() as sct:
        mons = sct.monitors
        mon = mons[min(max(1, int(cfg.get("monitor", 1))), len(mons) - 1)]
        shot = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    scale = min(1.0, 1600 / shot.shape[1], 900 / shot.shape[0])
    view = cv2.resize(shot, None, fx=scale, fy=scale) if scale < 1 else shot
    win = "Drag box around the WHEEL, then ENTER (C = cancel)"
    x, y, w, h = cv2.selectROI(win, view, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win)
    if w < 50 or h < 50:
        return None
    return {"left": int(mon["left"] + x / scale), "top": int(mon["top"] + y / scale),
            "width": int(w / scale), "height": int(h / scale)}


# ---------------------------------------------------------------------------
# Web server
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(16).hex()
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

OVERLAY_HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Prediction Perk Overlay</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.5/socket.io.min.js"></script>
<style>
 body{margin:0;background:transparent;font-family:'Segoe UI',system-ui,sans-serif;color:#fff;overflow:hidden}
 #hud{position:absolute;top:15px;right:15px;width:320px;background:rgba(8,12,24,.9);border:2px solid #ffaa00;border-radius:10px;padding:12px;box-shadow:0 0 15px rgba(255,170,0,.4)}
 .header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid rgba(255,170,0,.3);padding-bottom:6px;margin-bottom:10px}
 .title{font-size:11px;font-weight:800;letter-spacing:1.2px;color:#ffaa00;text-transform:uppercase}
 .badge{background:linear-gradient(135deg,#ffd000,#ff7700);color:#000;font-size:9px;font-weight:900;padding:2px 6px;border-radius:3px}
 .meta{display:flex;justify-content:space-between;font-size:10px;color:#00ffcc;margin-bottom:8px}
 .card{background:rgba(255,255,255,.04);border-left:3px solid #00d2ff;border-radius:5px;padding:8px}
 .card.locked{border-left-color:#ffd000;background:rgba(255,170,0,.08)}
 .row{display:flex;justify-content:space-between;font-size:10px;color:#ccc;margin-bottom:5px}
 .pill{font-size:8px;font-weight:bold;padding:1px 4px;border-radius:2px;background:#00d2ff;color:#000}
 .card.locked .pill{background:#ffd000;animation:blink 1s infinite alternate}
 .zone{display:flex;gap:5px;align-items:center}
 .pocket{border:1px solid rgba(255,255,255,.25);border-radius:4px;padding:3px 6px;font-size:12px;font-weight:bold;min-width:18px;text-align:center}
 .p-red{background:#a3121c}.p-black{background:#111}.p-green{background:#0b7a35}
 .pocket.center{outline:2px solid #ffd000;transform:scale(1.12)}
 .bar-bg{height:3px;background:rgba(255,255,255,.1);border-radius:2px;margin-top:6px;overflow:hidden}
 .bar{height:100%;background:#00ffcc}.card.locked .bar{background:#ffd000}
 .idle{color:#888;font-size:11px;text-align:center;padding:12px}
 .foot{font-size:8px;color:#666;margin-top:6px;text-align:right}
 @keyframes blink{0%{opacity:.6}100%{opacity:1}}
</style>
</head>
<body>
<div id="hud">
 <div class="header"><span class="title">Prediction Perk System</span><span class="badge">{{ level|upper }} LEVEL</span></div>
 <div class="meta"><span id="st">● ENGINE: STARTING</span><span id="rpm">WHEEL: -- RPM</span></div>
 <div id="c"><div class="idle">Waiting for feed...</div></div>
 <div class="foot">Spread = model uncertainty, not a hit rate</div>
</div>
<script>
 const RED=new Set([1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36]);
 const col=p=>p===0?'p-green':(RED.has(p)?'p-red':'p-black');
 const s=io({transports:['websocket','polling']}),c=document.getElementById('c');
 s.on('update_hud',d=>{
  document.getElementById('rpm').innerText=`WHEEL: ${d.wheel_rpm} RPM`;
  document.getElementById('st').innerText=`● ${d.status}`;
  if(!d.balls.length){c.innerHTML=`<div class="idle">${d.status}</div>`;return;}
  const b=d.balls[0];
  c.innerHTML=`<div class="card ${b.lock_status==='LOCK'?'locked':''}">
   <div class="row"><b>BALL</b><span>${b.ball_rps} rev/s | drop in ${b.t_drop}s</span><span class="pill">${b.lock_status}</span></div>
   <div class="zone">${b.target_pockets.map(p=>`<div class="pocket ${col(p)} ${p===b.center_pocket?'center':''}">${p}</div>`).join('')}
    <span style="font-size:9px;color:#ffaa00;margin-left:auto">±${b.spread} pockets</span></div>
   <div class="bar-bg"><div class="bar" style="width:${b.quality}%"></div></div></div>`;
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


def pause_exit():
    if FROZEN:
        try:
            input("Press Enter to exit...")
        except (EOFError, RuntimeError):
            pass


# ---------------------------------------------------------------------------
# GUI helpers
# ---------------------------------------------------------------------------
KEY_LEFT = {2424832, 65361, 81}
KEY_UP = {2490368, 65362, 82}
KEY_RIGHT = {2555904, 65363, 83}
KEY_DOWN = {2621440, 65364, 84}
MON_WIN = "Monitor  [R]area [Arrows]move [+/-]size [C]calibrate [A]auto [Q]quit"
TUNE_WIN = "Tuning"


class ManualCalib:
    def __init__(self):
        self.active = False
        self.pts = []

    def start(self):
        self.active, self.pts = True, []

    def on_mouse(self, event, x, y, flags, param):
        if self.active and event == cv2.EVENT_LBUTTONDOWN:
            self.pts.append((x, y))

    def prompt(self):
        return ["Click wheel CENTER", "Click outer RIM of ball track", "Click the green 0 pocket"][len(self.pts)]


def setup_tuning(cfg):
    cv2.namedWindow(TUNE_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TUNE_WIN, 420, 220)
    for name, mx in (("ball_v_min", 255), ("ball_s_max", 255), ("motion_thr", 100),
                     ("zero_s_min", 255), ("zero_v_min", 255)):
        cv2.createTrackbar(name, TUNE_WIN, int(cfg[name]), mx, lambda v: None)


def read_tuning(cfg):
    for name in ("ball_v_min", "ball_s_max", "motion_thr", "zero_s_min", "zero_v_min"):
        try:
            cfg[name] = cv2.getTrackbarPos(name, TUNE_WIN)
        except cv2.error:
            pass


def hud_text(frame, lines):
    y = 20
    for ln in lines:
        cv2.putText(frame, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(frame, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 18


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global CFG
    CFG = load_config()
    cfg = CFG
    port = int(cfg["port"])
    if not port_free(port):
        print(f"[!] Port {port} busy. Edit 'port' in {CONFIG_PATH}.")
        pause_exit()
        return

    print(f"[+] Overlay: http://localhost:{port}  (Streamlabs Browser Source 350x400)")
    print(f"[+] Config:  {CONFIG_PATH}")
    print("[+] Monitor keys: R=drag area, arrows=move, +/-=size, C=calibrate, A=auto, Q=quit")

    threading.Thread(target=run_server, args=(cfg["host"], port), name="web", daemon=True).start()

    show = bool(cfg["show_monitor"])
    if show and cfg.get("calib") is None:
        bb = pick_region(cfg)
        if bb:
            cfg["capture_bbox"] = bb
            save_config(cfg)

    capture = AsyncCapture(cfg["capture_bbox"])
    engine = Engine(cfg)
    mc = ManualCalib()
    if show:
        cv2.namedWindow(MON_WIN, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(MON_WIN, mc.on_mouse)
        setup_tuning(cfg)

    emit_interval = 1.0 / max(1, int(cfg["emit_hz"]))
    last_emit, fps, fps_t, fps_n = 0.0, 0.0, time.perf_counter(), 0
    last_frame = None

    def move_bbox(dx=0, dy=0, dw=0):
        bb = cfg["capture_bbox"]
        bb["left"] += dx
        bb["top"] += dy
        bb["width"] = max(200, bb["width"] + dw)
        bb["height"] = max(200, bb["height"] + dw)
        bb["left"] -= dw // 2
        bb["top"] -= dw // 2
        capture.set_bbox(bb)
        engine.set_calib(engine.calib["cx"] - dx + dw // 2, engine.calib["cy"] - dy + dw // 2,
                         engine.calib["r"]) if engine.calib else engine.reset_tracking()

    try:
        while True:
            if capture.error is not None:
                raise RuntimeError(f"capture failed: {capture.error}")
            try:
                frame, ts, _bb = capture.frame_queue.get(timeout=0.5)
            except Empty:
                frame = None

            if frame is not None:
                last_frame = frame
                if engine.calib is None and not mc.active:
                    engine.auto_calibrate(frame)
                if not mc.active:
                    engine.process(frame, ts)
                fps_n += 1
                now = time.perf_counter()
                if now - fps_t >= 1.0:
                    fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
                if now - last_emit >= emit_interval:
                    last_emit = now
                    socketio.emit("update_hud", engine.hud_payload())

            if not show:
                continue

            read_tuning(cfg)
            if last_frame is not None:
                view = last_frame.copy()
                if mc.active:
                    for p in mc.pts:
                        cv2.drawMarker(view, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
                    if len(mc.pts) >= 3:
                        (cx, cy), rim, z = mc.pts[:3]
                        R = math.hypot(rim[0] - cx, rim[1] - cy)
                        pr = math.hypot(z[0] - cx, z[1] - cy) / max(R, 1)
                        engine.set_calib(cx, cy, R, pr)
                        mc.active = False
                        save_config(cfg)
                        print(f"[+] Manual calibration saved: center=({cx},{cy}) r={int(R)} pocket_ring={pr:.2f}")
                    else:
                        hud_text(view, ["CALIBRATION: " + mc.prompt()])
                else:
                    engine.draw(view)
                    p = engine.last_pred
                    lines = [f"{engine.status}   wheel {abs(engine.wheel.omega) * 60 / TWO_PI:.1f} rpm   {fps:.0f} fps"]
                    if p:
                        lines.append(f"drop {p['t_drop']}s  ->  {p['center_pocket']}  zone {p['target_pockets']}  +/-{p['spread']}")
                    bb = cfg["capture_bbox"]
                    lines.append(f"area {bb['width']}x{bb['height']} @ {bb['left']},{bb['top']}")
                    hud_text(view, lines)
                cv2.imshow(MON_WIN, view)

            k = cv2.waitKeyEx(1)
            if k == -1:
                continue
            ch = k & 0xFF
            if ch in (ord("q"), 27):
                break
            elif k in KEY_LEFT:
                move_bbox(dx=-10)
            elif k in KEY_RIGHT:
                move_bbox(dx=10)
            elif k in KEY_UP:
                move_bbox(dy=-10)
            elif k in KEY_DOWN:
                move_bbox(dy=10)
            elif ch in (ord("+"), ord("=")):
                move_bbox(dw=40)
            elif ch in (ord("-"), ord("_")):
                move_bbox(dw=-40)
            elif ch == ord("r"):
                bb = pick_region(cfg)
                if bb:
                    cfg["capture_bbox"] = bb
                    capture.set_bbox(bb)
                    engine.calib = None
                    cfg["calib"] = None
                    engine.reset_tracking()
                    last_frame = None
            elif ch == ord("c"):
                mc.start()
            elif ch == ord("a"):
                engine.calib = None
                cfg["calib"] = None
                engine.reset_tracking()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[!] Fatal: {e}")
        pause_exit()
    finally:
        save_config(cfg)
        capture.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
