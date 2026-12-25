# vision-target-tracker

**Real-time visual target tracker for gimbal control: MOSSE/KCF correlation filters, scale estimation, PSR confidence, Kalman prediction through occlusion and a PID-driven pan/tilt loop — in dependency-light C++17.**

[![CI](https://github.com/bekirhankarakurt/vision-target-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/bekirhankarakurt/vision-target-tracker/actions/workflows/ci.yml)
[![CodeQL](https://github.com/bekirhankarakurt/vision-target-tracker/actions/workflows/codeql.yml/badge.svg)](https://github.com/bekirhankarakurt/vision-target-tracker/actions/workflows/codeql.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fbekirhankarakurt.github.io%2Fvision-target-tracker%2Fcoverage%2Fbadge.json)](https://bekirhankarakurt.github.io/vision-target-tracker/coverage/)
[![Release](https://img.shields.io/github/v/release/bekirhankarakurt/vision-target-tracker)](https://github.com/bekirhankarakurt/vision-target-tracker/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv)
![Platform](https://img.shields.io/badge/platform-linux--x86__64-lightgrey)

**[Documentation](https://bekirhankarakurt.github.io/vision-target-tracker/)** · [API reference](https://bekirhankarakurt.github.io/vision-target-tracker/api/) · [Coverage report](https://bekirhankarakurt.github.io/vision-target-tracker/coverage/) · [Releases](https://github.com/bekirhankarakurt/vision-target-tracker/releases)

## Why / what

- **Electro-optical tracking loop end to end:** capture → correlation tracker → Kalman → PID gimbal → telemetry overlay, the same chain used in EO/IR pods and UAV camera turrets.
- **Tracker maths implemented from scratch** (FFT via `cv::dft` only): MOSSE, Gaussian-kernel KCF on intensity + gradient features, DSST-style scale filter, PSR confidence. No `cv::Tracker*`, no HOG, no ML runtime.
- **Robust to occlusion:** PSR gating, constant-velocity Kalman coasting, `TRACKING → OCCLUDED → LOST` state machine with an expanding search grid for reacquisition.
- **Real time on a CPU core:** 1.9 ms (MOSSE) / 2.5 ms (KCF) mean per-frame latency at 640×480, including scale estimation.
- **Measurable:** deterministic synthetic sequence with ground truth; CI fails if mean IoU drops below 0.65 or centre error exceeds 8 px.

## Demo

![Tracking demo: textured target with scale change and occlusion, gimbal boresight and telemetry overlay](docs/demo.gif)

*Synthetic test sequence (`vtt_synth`) tracked by KCF. Green corners = TRACKING, amber = OCCLUDED (Kalman coasting), red = LOST (grey rectangle = expanding search region). Cyan reticle = simulated gimbal boresight; bottom-right inset = narrow-FOV payload view (×4).*

## Quick start (60 s)

```bash
sudo apt-get install -y build-essential cmake libopencv-dev
git clone https://github.com/bekirhankarakurt/vision-target-tracker.git
cd vision-target-tracker
cmake -S . -B build && cmake --build build -j
ctest --test-dir build
```

```bash
./build/vtt                     # webcam 0: live view; drag a box or click an object to lock it
```

No camera? Generate the synthetic sequence and track it headless:

```bash
./build/vtt_synth --out synthetic.avi --gt synthetic_gt.csv
./build/vtt --input synthetic.avi --gt synthetic_gt.csv --headless
```

## AI detection + depth (Python)

Optional companion in [`python/`](python/README.md). It runs YOLO on an Orbbec depth camera, a webcam, or a video file and, when depth is available, shows the median distance inside each box. The C++ tracker is unchanged: this tool is not linked into `vtt` and it does not add an ML runtime to the C++ build.

`pyorbbecsdk2` is only needed for Orbbec depth cameras. Webcam and file input need `ultralytics`, `opencv-python`, and `numpy`.

```bash
python -m pip install -r python/requirements.txt
python python/vtt_detect.py --source webcam --classes bottle,person --track --csv detections.csv
```

If the Orbbec SDK is missing or no device is found, the default `--source orbbec` prints a warning and uses webcam 0. Distance is the median of the valid depth pixels in the central 40% of each box, in metres. The CLI, the CSV columns, and the unit tests are in [python/README.md](python/README.md).

## Detect + track (YOLO corrects the tracker)

A correlation filter only knows the pixels inside the first box. On a hand-held deodorant (KCF, 1280x720, box 115x367 px) it drifted onto the static desk with a high PSR (150-250) and a scale of 1.47: confident, wrong, never `LOST`. A trained YOLO model finds the object every frame but needs a GPU. Together they are fast and stay on target.

```
camera -> vtt (tracker, GUI) --UDP JPEG frames--> python/vtt_detector_server.py (YOLO)
              ^                                              |
              +------- "DET id x y w h conf [infer_ms]" -----+
```

`DetectionFusion` (`src/fusion.cpp`, unit-tested) decides what a detection does:

| Situation | Action |
|---|---|
| Nothing locked, `--auto-lock`, 2 consistent detections | lock onto the object |
| Locked target overlaps a detection | target becomes *detector-backed* |
| Backed target, IoU 0.30-0.75 with a fresh detection | **refine** when the motion-compensated box is outside a deadband of the current tracker box; the lock moves halfway toward that detection |
| Backed target, IoU < 0.30 twice in a row, or `LOST` | **re-anchor** on the detection |
| Target the detector never confirmed (a cup you clicked) | never overridden |

Refine estimates speed as the mean centre velocity over the last 8 tracking frames. The detection is shifted by velocity times its age only when that speed is above 1.5 px/frame. A still target keeps a zero shift, so tracker jitter stays out of the next lock. After the shift, refine is skipped when the centre offset is under 8% of the current width and of the current height, and both side ratios are within 15% of 1. Otherwise the lock moves halfway from the current box to the shifted detection, centre and size separately.

The box drawn on screen and the gimbal aim point pass through a One Euro filter while the state is tracking or occluded (minimum cutoff 1.5 Hz, beta 0.02). `--smooth-min-cutoff`, `--smooth-beta`, and `--no-smooth` change or disable it. The filter resets on lock, release, and re-anchor, and it keeps its state across a refine so the picture does not jump. Accuracy metrics and the CSV columns `x,y,w,h,cx,cy` stay on the raw tracker box. Each telemetry row appends `smooth_cx,smooth_cy`.

Detections are compared with the tracker box of the frame they were computed on, not the current one. The server drops frames that queued up while YOLO was busy, so it always answers the newest frame.

Protocol: frame datagram = `"VTF1"`, uint32 frame id, uint16 width, uint16 height (little endian) + JPEG at most 640 px wide. Reply = `DET <id> <x> <y> <w> <h> <conf> [<infer_ms>]` in original pixels, or `NONE <id> [<infer_ms>]`. `infer_ms` is the detector's inference time in milliseconds. Lines without that field still parse.

```bash
python python/vtt_detector_server.py --model python/models/deodorant_seg2.pt
./build/vtt --camera 0 --detector 127.0.0.1:5601 --auto-lock
```

Optional TensorRT speed-up (export on your machine; the server loads a `.engine` or `.onnx` the same way as a `.pt`):

```bash
yolo export model=models/deodorant_seg2.pt format=engine half=True
```

### Latency

The live `DET` line shows `rtt NN ms` and `yolo NN ms`. `rtt` is the time from the start of JPEG encode for that frame id until the matching reply (the last 120 sends are remembered). `yolo` is `infer_ms` from the reply. At exit, every run prints capture time, and a run with `--detector` also prints:

```text
capture ms  mean …  p95 …
detector rtt ms  mean …  p50 …  p95 …, replies N, refines N, re-anchors N
```

| Stage | What it costs | Where to read it |
|---|---|---|
| Capture | `capture.read()`. A live camera sets the driver buffer to one frame so a slow loop does not queue stale images. `--cam-width`, `--cam-height` (`0` = driver default) and `--cam-fps` request a mode; the startup line is the size and fps the driver actually delivered. | `capture ms` mean/p95. A mean near the frame period means the camera is pacing the loop. |
| JPEG + UDP | Resize to at most 640 px wide, JPEG-encode, send. | Inside `rtt`, ahead of `yolo`. |
| YOLO | Inference. `--half` is FP16 on CUDA (default on when CUDA is available; `--no-half` disables it). The server warms up on a blank image before it prints `detector ready`. `--imgsz` sets the inference size. | `yolo NN ms` |
| Reply | UDP reply matched to the frame id. | `rtt` (JPEG + network + YOLO + scheduling). The gap `rtt − yolo` is everything except inference. |
| Fusion | Refine or re-anchor on the tracker thread after the reply is parsed. A still target stays inside the refine deadband. | `refines` and `re-anchors` in the status line and the exit summary. |

## Requirements

| Item | Version | Notes |
|---|---|---|
| C++ compiler | GCC ≥ 9 or Clang ≥ 10 | C++17; CI uses GCC 13 and Clang 18 |
| CMake | ≥ 3.16 | |
| OpenCV | 4.x | `core`, `imgproc`, `imgcodecs`, `videoio`, `highgui` (Ubuntu: `libopencv-dev`) |
| OS | Linux x86-64 | Tested on Ubuntu 24.04; the code is portable C++ |
| ffmpeg | optional | Only for `scripts/make_demo.sh` |

### Build options

| Option | Default | Effect |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | `Debug` for sanitizers/coverage |
| `VTT_BUILD_APPS` | `ON` | Build `vtt`, `vtt_synth` and `vtt_bench` |
| `VTT_BUILD_TESTS` | `ON` | Build unit/integration tests (CTest) |
| `VTT_WARNINGS_AS_ERRORS` | `OFF` | Add `-Werror` (on in CI) |
| `VTT_ENABLE_SANITIZERS` | `OFF` | AddressSanitizer + UndefinedBehaviorSanitizer |
| `VTT_ENABLE_COVERAGE` | `OFF` | gcov instrumentation for `gcovr` |
| `VTT_NATIVE_ARCH` | `OFF` | `-march=native` |

## Usage

```text
vtt [options]
  -i, --input PATH          Video file (default: webcam)       --camera N        Webcam index (0)
      --cam-width N         Capture width (0 = default)        --cam-height N    Capture height (0 = default)
      --cam-fps X           Capture frame rate                 --max-frames N    Stop after N frames
      --algo mosse|kcf      Correlation filter (kcf)           --roi x,y,w,h     Initial box (omit in the GUI to pick live)
      --thermal             Input is 16-bit PGM frames         --thermal-min-span N  Min counts stretched (32)
      --thermal-percentiles LO,HI  Counts mapped to black/white (0.5,99.9)
      --click-box N         Click-lock square side (80 px)     --no-scale        Disable scale estimation
      --psr-threshold X     Override tracking PSR gate
      --detector HOST:PORT  YOLO detect + track (UDP)          --detector-listen N   Reply port (5602)
      --detect-every N      Send every Nth frame (1..30)       --det-conf X      Min detection confidence (0.5)
      --auto-lock           Lock from detections when idle
      --smooth-min-cutoff HZ  One Euro min cutoff (1.5)       --smooth-beta V   One Euro beta (0.02)
      --no-smooth           Raw box for the overlay and the gimbal aim
      --hfov DEG            Scene camera FOV (60)              --max-rate DPS    Gimbal rate limit (120)
      --pid-kp/-ki/-kd X    PID gains (10 / 20 / 0.1)          --max-accel DPS2  Gimbal accel limit (600)
      --headless            No window (needs --roi or --gt)    --csv PATH        Per-frame telemetry CSV
      --output PATH         Overlay video (MJPG .avi)
      --gt PATH             Ground truth CSV (frame,x,y,w,h)   --min-iou X / --max-center-error PX  exit 2 if violated
```

Run `./build/vtt --help` for the full text. At exit `vtt` prints tracker latency (mean/p50/p95/max), throughput, capture time (mean/p95) and, with `--gt`, mean IoU, centre error, success rate and precision. With `--detector` it also prints detector round-trip mean/p50/p95, reply count, refines and re-anchors. See [Latency](#latency).

### Controls

The GUI window shows the live camera immediately. With no target the tracker stays `IDLE` and the gimbal receives no aim. Drag a rectangle on the video and release to lock it when the box is at least 8×8 px, or click to lock a `--click-box` square (default 80 px, range 16..400) centred on the click. Right-click or `x` releases the target. A drag or click while tracking switches to the new target. `--roi` and `--gt` still lock on the first frame, in the GUI and in `--headless`.

The gimbal inset is painted on the camera frame at the same image size, so mouse positions map directly to frame pixels. Presses outside the frame are ignored. With `--detector`, the bottom status line shows the reply rate, `rtt NN ms`, `yolo NN ms`, refine and re-anchor counts, and `[backed]` once the detector has confirmed the lock.

| Input | Action |
|---|---|
| Drag | Rubber-band a box on the live video; release locks it when it is at least 8×8 px |
| Click | Lock a square of `--click-box` pixels (default 80) centred on the click |
| Right click / `x` | Release the target (`IDLE`) |
| `q` / `Esc` | Quit |
| `Space` | Pause / resume |
| `a` | Switch MOSSE ↔ KCF (re-initialised only while a target is locked) |
| `g` | Toggle the gimbal payload inset |
| `c` | Re-centre the gimbal |
| `h` | Toggle the help panel |

### Recipes

**Webcam with live selection** (laptop camera, KCF):

```bash
./build/vtt --camera 0 --algo kcf --click-box 96
```

The stream keeps running. Drag a box around the object, or click it to lock a 96 px square. Right-click or `x` lets go.

**Video file with a known start box, saving telemetry and an annotated video:**

```bash
./build/vtt --input synthetic.avi --roi 288,284,64,48 --csv track.csv --output annotated.avi
```

**Headless benchmark with accuracy gates** (what CI runs):

```bash
./build/vtt --input synthetic.avi --gt synthetic_gt.csv --algo mosse --headless --min-iou 0.65 --max-center-error 8
```

**Gimbal simulation tuning** — slower, softer turret and a narrower scene camera; compare `pan_err_deg`/`tilt_err_deg` in the CSV:

```bash
./build/vtt --input synthetic.avi --gt synthetic_gt.csv --headless --hfov 40 --pid-kp 6 --pid-ki 8 --pid-kd 0.05 --max-rate 60 --max-accel 200 --csv gimbal.csv
```

**16-bit thermal input** (generated here as a synthetic sequence):

```bash
./build/vtt_synth --thermal --frames 100 --out thermal.pgm --gt thermal_gt.csv
./build/vtt --thermal --input thermal.pgm --gt thermal_gt.csv --headless
```

See [Thermal input](#thermal-16-bit-input).

**Harder occlusion** (35 frames fully hidden while the target moves and shrinks → LOST, then reacquired; mean IoU ≈ 0.80):

```bash
./build/vtt_synth --out long_occlusion.avi --gt long_occlusion_gt.csv --occlusion-hold 35
./build/vtt --input long_occlusion.avi --gt long_occlusion_gt.csv --headless --csv long.csv
```

## Benchmarking on OTB / VOT / GOT-10k sequences

`vtt_bench` runs the tracker on sequences stored in the usual public layouts and reports one-pass OTB metrics. No dataset is downloaded or bundled; point `--dataset` at a directory you already have.

**Layout.** A sequence directory contains `groundtruth_rect.txt` (OTB) or `groundtruth.txt` (VOT / GOT-10k). Multi-target OTB files `groundtruth_rect.1.txt`, `groundtruth_rect.2.txt`, … are each evaluated as their own sequence (`Name.1`, `Name.2`). Images (`.jpg`, `.jpeg`, `.png`, `.bmp`, any case) are read from `<seq>/img`, otherwise `<seq>/color`, otherwise `<seq>` itself, in natural file-name order (`2.jpg` before `10.jpg`). The root given to `--dataset` may be one sequence or a folder of sequences. Ground-truth lines hold `x,y,w,h` or an 8-value polygon (reduced to its axis-aligned box). Values may be separated by commas, tabs or spaces. `NaN` lines and boxes with width or height ≤ 0 stay in the list as unannotated frames. OTB `groundtruth_rect.txt` coordinates are 1-based and are converted to 0-based on load; `groundtruth.txt` is used as written. If `frames.txt` is present it holds the 1-based `first,last` annotated image range. Otherwise annotation starts at the first image, except the OTB `David` sequence when it has more images than annotation lines: those annotations start at image 300.

**Protocol.** The tracker is initialised on the first annotated frame with the ground-truth box and then runs once through the remaining frames with no re-initialisation. This is the OTB one-pass protocol, not the VOT reset protocol. VOT polygons are scored as axis-aligned boxes.

**Metrics** (unannotated frames are skipped; overall figures are the unweighted mean over sequences):

- **Success / AUC:** Success(*t*) is the fraction of annotated frames with IoU > *t* for *t* = 0, 0.05, …, 1.0. AUC is the mean of those 21 values.
- **Precision:** fraction of annotated frames whose centre error is ≤ 20 px.
- **Normalised precision:** same test after dividing the centre offset in *x* by the truth width and in *y* by the truth height, at threshold 0.2.
- **Mean IoU:** average overlap on annotated frames.
- **FPS:** `Tracker::update` time only.

```bash
./build/vtt_synth --frames-dir synth_otb --frames 80
./build/vtt_bench --dataset synth_otb --algo both --csv bench.csv --results bench_results
./build/vtt_bench --dataset /path/to/OTB --algo kcf --sequence David
```

`--results DIR` writes `DIR/<algo>/<sequence>.txt` with one `x,y,w,h` line per evaluated frame, in the same coordinate base as that sequence's ground truth. `--min-auc` and `--min-precision` make the process exit with code 2 when the overall value is below the threshold.

## Thermal (16-bit) input

`--thermal` reads `--input` as one or more binary PGM (`P5`) images stored back to back, with maxval 256..65535, samples most significant byte first and sides up to 8192 px. All frames must have the same size. Each frame is stretched to 8 bits and then follows the normal path (tracker, overlay, detector, gimbal). Without `--thermal`, 8-bit input is handled as before.

- **Contrast:** counts at the 0.5 and 99.9 percentiles of the frame map to black and white, and values outside are clipped, so a few hot or dead pixels do not compress the scene. A small, very hot target that covers less than 0.1 % of the frame is clipped too; raise the upper value with `--thermal-percentiles LO,HI` to keep its detail.
- **Flat frames:** a range under `--thermal-min-span` counts (default 32) is widened around its middle, so sensor noise is not blown up to full contrast. A uniform frame becomes mid-gray.
- **Bad data:** a malformed header, an 8-bit PGM, truncated pixels, a sample above maxval or a change of size stops the run with an error naming the file and frame.

PGM carries no frame rate, so the gimbal simulation and `--output` use 30 fps. The range is computed per frame with no temporal smoothing, and there is no non-uniformity correction, bad-pixel replacement or temperature conversion.

**Tested with synthetic data only.** The test frames come from `vtt_synth --thermal`, which maps the gray scene to a narrow band of counts and adds stuck pixels; it is not a radiometric model. No real IR sensor or recording has been used.

## Architecture

```text
 ┌──────────┐  BGR   ┌──────────────────────────────────────────┐  centre, ┌──────────────┐ bearing ┌───────────────────┐
 │ Capture  │──────▶│ Tracker                                  │  state   │ Kalman (CV)  │ (deg)   │ Gimbal sim        │
 │ webcam / │       │  gray → patch (padding 2.5, 64 px²)       │────────▶│ x=[px py vx vy]│──────▶│ PID pan + PID tilt│
 │ file     │       │  MOSSE | KCF response → peak, PSR         │◀────────│ predict/correct│        │ rate/accel/angle  │
 └──────────┘       │  1-D scale filter (15 levels)             │ prior    └──────────────┘        │ limits, boresight │
                    │  state machine TRACKING/OCCLUDED/LOST     │                                   └─────────┬─────────┘
                    └───────────────┬──────────────────────────┘                                             │
                                    │ TrackOutput (box, psr, scale, search region)                          │ GimbalState
                                    ▼                                                                         ▼
                    ┌──────────────────────────────────────────────────────────────────────────────────────────────┐
                    │ Overlay (box, reticle, payload inset, HUD) · CSV telemetry · accuracy/latency statistics     │
                    └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

Per frame: Kalman **predict** → correlate at the predicted centre (round-robin grid of centres × scales when LOST, plus one re-centred re-evaluation of the best peak) → **PSR gate** → on success: scale filter, Kalman **correct**, model update (only if PSR ≥ update threshold); on failure: coast on the prior. The gimbal tracks the measured centre while TRACKING/OCCLUDED and decelerates to rest when LOST.

### Design trade-offs

| Decision | Why | Cost |
|---|---|---|
| Fixed 64×64-equivalent patch, resized from a padded window | Constant FFT cost regardless of target size | Small targets are upsampled (no extra detail) |
| Separate 1-D scale filter instead of a 3-level translation pyramid | The pyramid approach drifted to small scales with KCF (IoU 0.39 → 0.91 after the switch) | +1.2 ms per frame |
| PSR gating with separate track/update/reacquire thresholds | Prevents model corruption by occluders; hysteresis avoids flicker | Short partial occlusions may trigger OCCLUDED |
| Constant-velocity Kalman on the centre only | Simple, observable, good for 0.3–1 s gaps | Manoeuvring targets drift during long occlusions |
| Velocity damping + expanding grid × 3 scale hypotheses when LOST, swept round-robin | Finds targets that moved and changed size while hidden at a fixed cost (24 windows per frame) | A full sweep takes several frames, so reacquisition lags by a few frames |
| Gimbal driven from the wide scene camera bearing | Runs on any webcam/video without hardware | Gimbal motion does not feed back into the image |
| Hand-written test harness (no GoogleTest) | Single dependency, fast CI | Fewer assertion helpers |

## Algorithm notes

**MOSSE** (Bolme et al., 2010). With preprocessed patch $f$ (log, zero-mean/unit-variance, cosine window), desired Gaussian response $g$ and $\hat{\cdot}$ the 2-D DFT:

$$H^{*}=\frac{A}{B},\qquad A_t=\eta\,\hat{G}\odot\hat{F}_t^{*}+(1-\eta)A_{t-1},\qquad B_t=\eta\,\hat{F}_t\odot\hat{F}_t^{*}+(1-\eta)B_{t-1}$$

Response $r=\mathcal{F}^{-1}(\hat{Z}\odot H^{*})$. The filter is initialised from 8 randomly rotated/scaled copies of the first patch.

**KCF with a Gaussian kernel** (Henriques et al., 2015), features $x$ = {intensity, $\partial_x$, $\partial_y$}, $C=3$ channels, $N$ pixels:

$$k^{xz}=\exp\!\left(-\frac{1}{\sigma^{2}NC}\max\!\Big(0,\ \lVert x\rVert^{2}+\lVert z\rVert^{2}-2\,\mathcal{F}^{-1}\big(\textstyle\sum_c \hat{x}_c^{*}\odot\hat{z}_c\big)\Big)\right)$$

$$\hat{\alpha}=\frac{\hat{y}}{\hat{k}^{xx}+\lambda},\qquad r=\mathcal{F}^{-1}\big(\hat{k}^{xz}\odot\hat{\alpha}\big)$$

**Scale** (DSST-style): $S=15$ samples at $a^{n}$, $a=1.025$, each a $D$-dimensional feature vector; a 1-D MOSSE filter across the scale dimension picks $n^{*}=\arg\max r(n)$ and $s\leftarrow s\,a^{n^{*}}$.

**Confidence** — peak-to-sidelobe ratio over the response excluding an 11×11 window around the peak:

$$\mathrm{PSR}=\frac{r_{\max}-\mu_{\text{side}}}{\sigma_{\text{side}}}$$

**Kalman** (constant velocity, white-noise acceleration $q$, $\Delta t$ = 1 frame):

$$x_{k}=Fx_{k-1},\quad P_k=FP_{k-1}F^{\top}+Q,\quad F=\begin{bmatrix}I&\Delta t\,I\\0&I\end{bmatrix},\quad Q=q\begin{bmatrix}\tfrac{\Delta t^4}{4}I&\tfrac{\Delta t^3}{2}I\\\tfrac{\Delta t^3}{2}I&\Delta t^2 I\end{bmatrix}$$

$$K=PH^{\top}(HPH^{\top}+R)^{-1},\quad x\leftarrow x+K(z-Hx),\quad P\leftarrow(I-KH)P(I-KH)^{\top}+KRK^{\top}$$

**Gimbal PID** per axis, error $e$ = target bearing − gimbal angle (pinhole model, $f=\tfrac{W/2}{\tan(\mathrm{HFOV}/2)}$, $\theta=\operatorname{atan2}(u-c_u,f)$):

$$u=K_p e+K_i\!\int e\,dt+K_d\,\dot e_{\text{filt}},\qquad \omega_{k}=\omega_{k-1}+\operatorname{clamp}\!\big(\operatorname{clamp}(u,\pm\omega_{\max})-\omega_{k-1},\ \pm\alpha_{\max}\Delta t\big)$$

Anti-windup: the integrator freezes while the output is saturated in the direction of the error, and $|\int e|$ is clamped. The derivative uses a first-order low-pass ($\tau$ = 20 ms).

## Benchmark

Synthetic sequence, 640×480, 300 frames (target 64×48 at scale 0.7–1.3, 26-frame occlusion), Release build, GCC 13, single process on an Intel Xeon @ 2.1 GHz (4 vCPU cloud VM). Latency = `Tracker::update` only; pipeline FPS includes video decoding.

| Configuration | Mean latency | p95 latency | Tracker FPS | Pipeline FPS | Mean IoU | Centre error |
|---|---|---|---|---|---|---|
| MOSSE + scale | 1.95 ms | 3.83 ms | 513 | 341 | 0.912 | 3.4 px |
| KCF + scale (default) | 2.49 ms | 9.11 ms | 401 | 294 | 0.911 | 3.5 px |
| MOSSE, `--no-scale` | 0.56 ms | 1.40 ms | 1795 | 678 | 0.655 | 2.4 px |
| KCF, `--no-scale` | 1.35 ms | 3.56 ms | 739 | 441 | 0.644 | 3.9 px |
| KCF, 35-frame full occlusion (`--occlusion-hold 35`) | — | — | — | — | 0.799 | 22.9 px |

All configurations stay an order of magnitude inside the 33 ms real-time budget at 30 FPS; the p95 tail comes from LOST frames, which evaluate a 24-window search sweep. Without scale estimation IoU collapses as the target grows and shrinks, even though the centre error stays low. Reproduce with:

```bash
./build/vtt --input synthetic.avi --gt synthetic_gt.csv --headless --algo kcf
```

## Testing

```bash
ctest --test-dir build --output-on-failure
```

| Suite | What it checks |
|---|---|
| `unit.spectral` | FFT round trip, complex division, Parseval, sub-pixel peak, PSR |
| `unit.filters` | MOSSE/KCF recover known translations (±0.6 px), adapt to appearance change, reject other textures |
| `unit.scale` | Scale filter converges to ±10 % size changes |
| `unit.kalman` | Velocity convergence, prediction through gaps, covariance symmetry |
| `unit.control` | PID saturation, anti-windup, integral clamp; gimbal convergence, rate/accel/angle limits |
| `unit.tracking` | Full pipeline on synthetic video: IoU > 0.65, centre error < 8 px, OCCLUDED during occlusion, LOST → reacquire |
| `unit.utils` | Metrics, CLI parsing, CSV I/O, overlay rendering |
| `unit.selection` | Drag, click, edge clamp, release, and the rubber band |
| `unit.thermal` | 16-bit PGM decoding and malformed input, percentile stretch with hot/dead pixels, flat and tiny frames (synthetic data) |
| `unit.dataset` | Sequence discovery, natural image order, OTB/VOT ground truth, multi-target files, frame alignment, one-pass AUC / precision |
| `integration.*` | `vtt_synth` → `vtt --headless --gt --min-iou 0.65 --max-center-error 8` for both algorithms, overlay video, synthetic 16-bit thermal sequence, `vtt_bench` on a synthetic OTB layout |

CI additionally runs the suite under ASan/UBSan, clang-tidy (`.clang-tidy`, warnings as errors), cppcheck and CodeQL, and publishes coverage to GitHub Pages.

## Troubleshooting / FAQ

**`error: cannot open camera`** — check `ls /dev/video*`, try `--camera 1`, and make sure your user is in the `video` group (`sudo usermod -aG video $USER`, then log out/in).

**`Could not find a package configuration file provided by "OpenCV"`** — install `libopencv-dev`, or point CMake at your build: `cmake -S . -B build -DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4`.

**No window / `cannot connect to X server`** — you are on a headless machine; use `--headless --roi x,y,w,h` (or `--gt`) and `--output annotated.avi`.

**The box drifts onto the background** — select a tighter box around the target only, try `--algo mosse` for highly textured targets, or raise the gate with `--psr-threshold 8`.

**Target goes OCCLUDED too often on a noisy webcam** — lower the gate (`--psr-threshold 4.5`); the PSR is shown live in the HUD.

**Released binary fails with `libopencv_*.so.406: not found`** — the release tarball links OpenCV dynamically; install `libopencv-dev` (Ubuntu 24.04) or build from source.

## Project structure

```text
.
├── apps/
│   ├── vtt.cpp              # tracker application: capture, GUI/headless loop, CSV, summary
│   ├── vtt_synth.cpp        # synthetic sequence + ground-truth generator
│   └── vtt_bench.cpp        # one-pass benchmark on OTB / VOT / GOT-10k layout sequences
├── include/vtt/             # public headers (documented with Doxygen)
│   ├── tracker.hpp          # pipeline + state machine
│   ├── mosse.hpp kcf.hpp    # translation correlation filters
│   ├── scale_filter.hpp     # 1-D scale filter
│   ├── spectral.hpp         # FFT helpers, peak, PSR
│   ├── features.hpp         # intensity / gradient features
│   ├── kalman.hpp           # constant-velocity Kalman filter
│   ├── pid.hpp gimbal.hpp   # control loop and 2-axis gimbal model
│   ├── synthetic.hpp        # deterministic test scene
│   ├── thermal.hpp          # 16-bit PGM input and contrast normalisation
│   ├── selection.hpp        # live drag / click / release gestures
│   ├── dataset.hpp          # OTB / VOT / GOT-10k sequence discovery and ground truth
│   └── overlay.hpp csv.hpp cli.hpp metrics.hpp types.hpp
├── src/                     # implementations
├── tests/                   # CTest suites + minimal harness, LSan suppressions
├── scripts/                 # demo GIF rendering, coverage badge
├── python/                  # optional YOLO detection, depth, and the detect + track server
├── docs/                    # demo.gif, Doxygen main page, Pages landing page
├── cmake/CompilerOptions.cmake
├── .github/                 # CI, CodeQL, Pages, release workflows, templates, Dependabot
├── Doxyfile  .clang-tidy  CHANGELOG.md  CONTRIBUTING.md  SECURITY.md
└── CMakeLists.txt
```

## Roadmap

- [x] MOSSE and Gaussian-kernel KCF on intensity/gradient features
- [x] Scale estimation, PSR confidence, Kalman coasting, lost/reacquire
- [x] PID gimbal simulation with anti-windup and rate limits
- [x] Synthetic ground-truth sequence and accuracy-gated CI
- [x] Detect + track: YOLO over UDP corrects the correlation tracker
- [ ] Gimbal hardware via ESP32
- [ ] Mask-centroid aiming
- [ ] Closed-loop gimbal: crop the scene by the boresight so control affects the image
- [ ] Interacting Multiple Model (CV + CA) filter for manoeuvring targets
- [x] Thermal (16-bit) input path and contrast normalisation for IR sensors (synthetic data only)
- [x] One-pass benchmark runner for OTB / VOT / GOT-10k sequence layouts (`vtt_bench`)
- [ ] Serial / UDP output of gimbal commands (e.g. MAVLink `GIMBAL_MANAGER_SET_ATTITUDE`)
- [ ] Multi-threaded capture / tracking pipeline and ARM (Jetson, Raspberry Pi) benchmarks

## License

[MIT](LICENSE) © Bekirhan Karakurt

Bekirhan Karakurt - [github.com/bekirhankarakurt](https://github.com/bekirhankarakurt)
