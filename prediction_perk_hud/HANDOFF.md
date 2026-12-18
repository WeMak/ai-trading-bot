# PredictionPerkHUD — Handoff

Status as of 2026-12-18. Branch: `claude/upbeat-shannon-dspnrl`.

## What it is
A Windows one-file EXE that screen-captures a roulette wheel from a stream. It tracks the ball and the wheel,
predicts the drop pocket, and serves the prediction to a Streamlabs/OBS browser-source overlay. It also logs
every spin so prediction accuracy can be measured against real results.

## Files (`prediction_perk_hud/`)
| File | Purpose |
|---|---|
| `prediction_perk_hud.py` | The whole app: capture, engine, logger, recorder/replay, Flask+Socket.IO server, monitor GUI |
| `PredictionPerkHUD.spec` | PyInstaller one-file spec (threading driver, eventlet excluded, UPX off) |
| `requirements.txt` | Pinned deps |
| `build.bat` | Local Windows build (venv → pip → pyinstaller) |
| `sim_test.py` | Synthetic-wheel accuracy test, runs headless: `python sim_test.py 20` |
| `demo_*.png/mp4` | Sim render + HUD screenshot |

CI: `.github/workflows/build-prediction-perk-hud.yml` builds on `windows-latest` on every push touching
`prediction_perk_hud/**`. It smoke-tests `/health` and uploads the `PredictionPerkHUD` artifact.
Latest good run: https://github.com/wemak/ai-trading-bot/actions/runs/50405766129

## Runtime
- Overlay: `http://localhost:5000` (browser source 350×400). Accuracy: `/stats` (HTML), `/stats.json`.
- Files next to the EXE: `config.json` (auto-created and saved on quit), `spins.jsonl` (one spin per line),
  `recordings/rec_*.mp4` with `.ts` timestamp sidecar.
- Monitor keys:
  - `R` drag a new capture area
  - arrows move it, `+`/`-` resize it
  - `C` manual calibration (click center → track rim → green 0)
  - `A` auto-calibrate (Hough circle)
  - `V` record, `S` print stats, `Q` quit
  - after each drop, type the winning number + Enter (`X` skips)
- Replay: drag a recording onto the EXE, or run `PredictionPerkHUD.exe path\to\rec.mp4`.

## Engine (deterministic — the original version injected random noise per perk tier; removed)
- **Ball:** 3-state Kalman filter (unwrapped angle, ω, α) with continuous-jerk process noise, `q=0.0005`.
  Single-ball association with an innovation gate. Track dropped after 0.5 s unseen.
  Detection: bright, low-saturation blobs ∩ motion mask ∩ track annulus; area scales with rim radius.
- **Wheel:** absolute angle from the green 0 pocket (HSV mask in the pocket-ring annulus). ω comes from a 3 s
  rolling least-squares fit. Re-locks after 8 consecutive outliers or a 1 s gap (fixed a bug where
  occlusion broke tracking for good).
- **Drop model:** ball leaves the track at `drop_rev_per_s` (0.55). Constant decel (fallback `default_decel`).
  Pocket = pocket under the ball at drop + `bounce_offset_pockets`.
  `numbering_clockwise` sets the on-screen pocket order.
- **"Spread"** = 1σ angle uncertainty propagated from the covariance, in pockets. It is not a hit rate,
  and the HUD says so.
- Perk level only changes the zone width (gold 3 / silver 5 / bronze 7).

## Verified
- Linux PyInstaller build. Windows CI build + `/health` smoke test.
- Socket.IO websocket transport. Record → replay → spin log. `/stats` renders.
- Sim, 20 spins, both directions, **no bounce, no stream delay**:

  | Lead | In 3-pocket zone | Exact |
  |---|---|---|
  | 10s | 75% | 15% |
  | 3s | 95% | 45% |
  | 1s | 100% | 70% |

  Random zone = 8.1%.

## Not verified / known limits
- **Never run against a real wheel by us.** User is collecting real spins now. Real accuracy is unknown.
- Real-world error sources not modelled: ball bounce/scatter (often 0–10 pockets), stream latency (2–5 s),
  non-constant decel (drag ∝ v²), camera angle (ellipse, not circle — calibration assumes a top-down circle),
  overlays/graphics covering the wheel.
- Online tables usually close bets ~5–10 s before the drop. The 8–10 s rows in `/stats` are the ones that
  matter for any betting use.
- Overlay pulls socket.io from cdnjs, so the browser source needs internet.
- GUI (selectROI, trackbars, key handling) was only exercised on Linux/Xvfb, not interactively on Windows.

## Next steps
1. Get 10–20 real recordings (`V`) plus their `spins.jsonl` from the user. Replay them to tune `ball_v_min`,
   `ball_s_max`, `motion_thr`, `drop_rev_per_s`, the track/pocket ring fractions and the zero HSV range.
2. If the camera is angled, add ellipse calibration: fit an ellipse and map to a circle with a homography
   before taking angles.
3. Estimate `bounce_offset_pockets` from the median signed miss once ~100+ real spins exist.
4. Consider a drag-based decel model (α = k₁ + k₂ω²) fit on the logged per-spin data.
5. Optionally bundle `socket.io.min.js` locally and serve it from Flask (removes the CDN dependency).
6. Judge results against the random baselines at ~200+ spins. Treat smaller samples as noise.
