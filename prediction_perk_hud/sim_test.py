"""
Synthetic wheel test for the PredictionPerkHUD engine (no screen, no GUI).

Draws a top-down wheel (green 0, pocket ring, white ball), spins it with
constant ball deceleration (no bounce), feeds frames to Engine + SpinLogger,
types in the true result, and prints the accuracy table.

Usage:  python sim_test.py [spins=20] [--video out.mp4]
"""
import sys, os, math, tempfile
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prediction_perk_hud as m

W, C, R, FPS = 800, (400, 400), 340, 30
ORDER, STEP = m.WHEEL_ORDER, 2 * math.pi / 37
rng = np.random.default_rng(1)
BG = cv2.GaussianBlur(rng.integers(20, 45, (W, W, 3)).astype(np.uint8), (9, 9), 0)


def frame(zero, ball):
    f = BG.copy()
    cv2.circle(f, C, R, (30, 60, 110), -1)
    cv2.circle(f, C, int(R * .80), (20, 40, 70), -1)
    for k, n in enumerate(ORDER):
        a0 = math.degrees(zero + (k - .5) * STEP)
        col = (40, 160, 20) if n == 0 else ((30, 30, 190) if n in m.RED else (25, 25, 25))
        cv2.ellipse(f, C, (int(R * .76),) * 2, 0, a0, a0 + math.degrees(STEP), col, -1)
    cv2.circle(f, C, int(R * .55), (40, 90, 140), -1)
    if ball is not None:
        p = (int(C[0] + R * .92 * math.cos(ball) + rng.normal(0, .7)),
             int(C[1] + R * .92 * math.sin(ball) + rng.normal(0, .7)))
        cv2.circle(f, p, 8, (245, 245, 245), -1)
    return f


def main():
    n_spins = int(next((a for a in sys.argv[1:] if a.isdigit()), 20))
    video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else None
    cfg = dict(m.DEFAULT_CONFIG)
    eng = m.Engine(cfg)
    eng.set_calib(C[0], C[1], R)
    log_path = os.path.join(tempfile.mkdtemp(), "spins.jsonl")
    lg = m.SpinLogger(log_path)
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, W)) if video else None
    r2 = np.random.default_rng(7)
    T0 = 0.0
    for spin in range(n_spins):
        s = 1 if spin % 2 == 0 else -1
        w0, dec = r2.uniform(11, 15), r2.uniform(.4, .6)
        ww = -s * r2.uniform(1.5, 2.5)
        z0, b0 = r2.uniform(0, 2 * math.pi), r2.uniform(0, 2 * math.pi)
        T = (w0 - 2 * math.pi * cfg["drop_rev_per_s"]) / dec
        for i in range(int((T + 2.5) * FPS)):
            t = i / FPS
            ze = (z0 + ww * t) % (2 * math.pi)
            b = (b0 + s * (w0 * t - .5 * dec * t * t)) % (2 * math.pi) if t < T else None
            f = frame(ze, b)
            eng.process(f, T0 + t)
            lg.observe(eng, T0 + t)
            if vw is not None and spin < 2:
                vw.write(eng.draw(f.copy()))
        bd = b0 + s * (w0 * T - .5 * dec * T * T)
        true = ORDER[int(round(((bd - (z0 + ww * T)) % (2 * math.pi)) / STEP)) % 37]
        for ch in str(true).encode() + b"\r":
            lg.key(ch)
        print(lg.msg)
        T0 += T + 5
    if vw is not None:
        vw.release()
    st = lg.stats()
    print(f"\n{st['spins_with_result']} spins")
    for x in st["by_lead"]:
        print(f"{x['lead_s']:>2}s  exact {x['exact_pct']:>5}% (rand {x['exact_random_pct']})  "
              f"zone {x['zone_pct']:>5}% (rand {x['zone_random_pct']})  avg miss {x['mean_abs_err']}")


if __name__ == "__main__":
    main()
