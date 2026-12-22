# Online 3D Scene Reconstruction from Stereo + IMU

CSE 527 course project. A stereo camera and an IMU are processed one frame at a time to produce a camera
trajectory and a dense 3D map of the scene. Learned stereo depth (FoundationStereo; DUSt3R in the first
design) supplies metric 3D points, IMU preintegration predicts the motion between frames, and
point-to-plane ICP against a local submap refines that prediction. The result is a dense stereo-inertial
odometry and mapping pipeline: the front end of a SLAM system, without loop closure or global optimisation.

The method was tuned on EuRoC MAV `V1_01_easy` and then run unchanged (only distance settings scaled) on
EuRoC `V2_01_easy`, KITTI raw drive 0027 (odometry sequence 07) and PennCOSYVIO.

---

## Contents

1. [Pipeline](#pipeline)
2. [Results](#results)
3. [Repository structure](#repository-structure)
4. [Code structure](#code-structure)
5. [Setup and running](#setup-and-running)
6. [Settings](#settings)
7. [Outputs](#outputs)
8. [Design history: DUSt3R to FoundationStereo](#design-history-dust3r-to-foundationstereo)
9. [Limitations](#limitations)
10. [Acknowledgements and licences](#acknowledgements-and-licences)

---

## Pipeline

```
 IMU (200 Hz) ──► preintegration ──► predicted pose (R, p, v)
                                           │ initial guess
 stereo pair ──► rectify ──► FoundationStereo ──► disparity ──► metric 3D points
 (20 Hz)                                                          │
                                                                  ▼
                       submap (last 35 frames) ──► point-to-plane ICP (Tukey loss)
                                                                  │
                                         acceptance gate (0.15 m / 5° from the IMU guess)
                                            │ accepted                     │ rejected
                                            ▼                              ▼
                              pose from ICP; velocity and          frame skipped,
                              rotation corrected by gains          IMU carries on
                                            │
                                            ▼
                              voxel map (2 cm voxels, kept after ≥ 2 observations)
```

Per frame:

1. **IMU prediction.** All IMU samples between the two camera timestamps are preintegrated
   (Forster et al., 2017) into ΔR, Δv, Δp in the body frame and combined with the last state to predict
   the new pose and velocity.
2. **Depth.** The stereo pair is undistorted and rectified with the calibration (`cv2.stereoRectify`).
   FoundationStereo gives a dense disparity *d*, converted to depth by *z = fB / d*. Points between
   0.2 m and 6 m are kept on EuRoC (see [presets](#dataset-presets) for other datasets).
3. **Registration.** The new points, placed in the world with the IMU prediction, are aligned to a submap
   of the last 35 frames using point-to-plane ICP (Open3D) with a Tukey robust loss. The residual is
   rᵢ = nᵀ(T pᵢ − qᵢ); points with |r| above the Tukey cutoff *k* get zero weight.
4. **Gate and fusion.** If ICP moves the pose more than 0.15 m or 5° from the IMU guess, the refinement is
   rejected. Otherwise the pose comes from ICP, and fixed gains feed the correction back into the state:
   `velocity_gain = 0.5` for the velocity, and `rot_gain = 0.1`, which keeps mostly the gyro's rotation,
   nudged by ICP.
5. **Map.** Points are added to a voxel map (2 cm on EuRoC). A voxel is kept only once it has been
   observed at least twice, which removes noise and most points on moving objects.

Ground truth is used only for the initial state (pose, velocity, IMU biases) at the first frame, and for
evaluation.

---

## Results

Final pipeline, same method everywhere. RMSE is without alignment; ATE is after rigid (Umeyama)
alignment; drift = final error / path length. Map accuracy needs a laser scan, which only EuRoC provides.

| Dataset | Sequence | Frames in map | Path | RMSE | ATE | Final | Drift | Map vs. scan (median) |
|---|---|---|---|---|---|---|---|---|
| EuRoC | V1_01_easy (tuning) | 2860 | 58.4 m | 0.445 m | 0.243 m | 0.347 m | 0.60 % | 14.2 cm |
| EuRoC | V2_01_easy | 2240 | 36.4 m | 0.929 m | 0.484 m | 1.047 m | 2.87 % | 31.3 cm |
| KITTI | drive 0027 (seq. 07) | 1106 | 692.1 m | 3.975 m | 1.817 m | 6.452 m | 0.93 % | – |
| PennCOSYVIO | `as` | 24 of 3107 | – | tracking lost after 1.2 s | | | | |
| PennCOSYVIO | `as`, indoor part | 92 of 1058 | – | tracking lost after 4.6 s | | | | |

**IMU only vs. IMU + ICP (V1_01).** Without ICP, dead reckoning reaches 373 m final error (639 % drift);
with ICP the error stays below 0.72 m throughout.

| Method | RMSE | ATE | Final | after 10 s | after 60 s |
|---|---|---|---|---|---|
| IMU only | 145.25 m | 105.51 m | 372.94 m | 1.45 m | 40.58 m |
| IMU + ICP | 0.445 m | 0.243 m | 0.347 m | 0.09 m | 0.69 m |

**Dynamic objects (KITTI 07).** Mask R-CNN segments people, bicycles, cars, motorcycles, buses and trucks;
three runs compare keeping everything, removing every detected object, and removing only objects judged
as moving.

| Points removed | RMSE | ATE | Drift | Share removed |
|---|---|---|---|---|
| none | 3.95 m | 1.81 m | 0.92 % | 0 % |
| every detected object | 4.90 m | 2.20 m | 1.14 % | 15.7 % |
| moving objects only | 3.93 m | 1.76 m | 0.92 % | 4.8 % |

The unfiltered pipeline already keeps moving objects out of the map (two-observation voxel rule, Tukey
loss in ICP). Removing every object hurts, because parked cars are useful static geometry. The motion
check also flags many parked cars as moving: the centre of the *visible* surface slides along a car as the
camera drives past.

**Runtime (Colab T4, median per frame).** FoundationStereo (32 iterations) 2128 ms, ICP 68 ms, submap
update 122 ms, map update 91 ms; whole pipeline ≈ 2.4 s per frame (0.4 frames/s). The design is online
(one frame at a time, no future frames), but not real-time on a T4.

---

## Repository structure

```
3D_Reconstruct_IMU_DUST3R/
├── dust3r_smoke_test.ipynb      # the whole pipeline, experiments and figures (Colab; stored with Git LFS)
├── src/
│   └── recon/                   # Python package imported by the notebook
│       ├── datasets.py          # KITTI / PennCOSYVIO → EuRoC layout converters + per-dataset presets
│       ├── imu/
│       │   ├── preintegration.py  # SO(3) helpers, IMU preintegration, state prediction
│       │   └── kalman.py          # error-state Kalman filter (alternative fusion, not the final one)
│       └── stereo/
│           └── foundation_stereo.py  # FoundationStereo wrapper (with attention-layout fix)
├── models/
│   └── dust3r/                  # copy of the official DUSt3R repository (naver/dust3r), for reference
├── results/                     # local outputs (git-ignored)
├── .gitattributes               # *.ipynb tracked with Git LFS (the notebook is ~190 MB with outputs)
└── .gitignore
```

The notebook keeps its own working copy of everything on Google Drive (see
[Setup](#setup-and-running)); `models/dust3r` is not imported by it, because the notebook clones DUSt3R
into Drive itself.

---

## Code structure

### `src/recon` package

**`imu/preintegration.py`**: IMU motion between two camera frames. Conventions: world z up,
g = (0, 0, −9.81), body frame = IMU frame, int64 nanosecond timestamps (EuRoC).

| Function / class | Purpose |
|---|---|
| `skew`, `so3_exp`, `so3_log`, `make_T` | SO(3) and SE(3) helpers (Rodrigues' formula and its inverse) |
| `Preintegrated` | Accumulates ΔR, Δv, Δp, Δt in the body frame at tᵢ, one sample at a time |
| `imu_window` | IMU samples covering [t_start, t_end], with the first and last intervals clipped (zero-order hold) |
| `preintegrate` | Bias-corrected preintegration between two camera timestamps |
| `predict` | World-frame state at tᵢ + preintegrated motion → predicted R, v, p at tⱼ |
| `body_to_camera` | Body pose + camera→body extrinsics (`T_BS`) → `T_world_cam` |

**`imu/kalman.py`**: `ImuKalmanFilter`, a 15-state error-state Kalman filter (position, velocity,
orientation, gyro and accelerometer biases). `predict_to()` propagates the state and covariance with the
IMU, `distance2()` gives the Mahalanobis distance of an ICP pose for gating, and `update()` corrects the
state (Joseph form). It is used with `reconstruct(..., fusion='kalman')`. The final pipeline uses the
simpler fixed-gain fusion instead (`fusion='gain'`).

**`stereo/foundation_stereo.py`**: `FoundationStereoRunner` loads the model once, and
`disparity(left, right)` returns the left image's disparity in pixels, with NaN where no match exists.
With `fix_attention=True` (default) it patches the repository's attention to torch's
(batch, heads, seq, dim) layout. The current upstream code attends across heads instead of across
disparities (upstream issue #239, PR #241). This also removes the need for flash-attn, which does not run
on a T4.

**`datasets.py`**: converts other datasets to EuRoC's ASL folder layout, so the notebook runs on them
unchanged.

- `prepare_kitti(out_root, date, drive)`: fetches only the rectified grayscale pair, the 100 Hz OXTS IMU
  and the calibration from the KITTI raw zips, using HTTP range requests (about 0.6 GB instead of 11 GB).
  The OXTS GPS/INS solution is the ground truth.
- `prepare_penncosyvio(out_root, seq)`: streams the VI-sensor stereo pair, its 200 Hz IMU and the AprilTag
  ground truth out of the 10.5 GB tar. Certificate checks are turned off for this one data server only,
  because its HTTPS certificate does not verify.
- `PRESETS` / `preset(dataset)`: per-dataset distance settings, merged into `CFG` after the settings cell
  ([see below](#dataset-presets)).

### Notebook `dust3r_smoke_test.ipynb`

Cells are numbered in their first comment line (`# 18. ...`). The main groups:

| Cells | Section | What it does |
|---|---|---|
| #1–#3 | Setup | Mount Drive, clone DUSt3R (with CroCo) into Drive, install dependencies |
| #4–#9 | Data | Choose `DATASET` / `SEQ`; download or convert the sequence; read calibration, timestamps, IMU, ground truth and laser scan; show a raw vs. rectified pair |
| #10–#13 | DUSt3R smoke test | Load DUSt3R, run one stereo pair, view confidence and depth, check the metric scale from the baseline |
| #14–#15 | IMU | Import `recon.imu`; synthetic tests of preintegration with known answers |
| #16, #16b | Pipeline setup | `CFG` settings, network crop and intrinsics, DUSt3R cache on Drive; FoundationStereo clone, checkpoints and loader |
| #17, #17b | Per-frame steps | Metric scale (`stereo_scale`), SGBM / FoundationStereo disparity, 3D points, ICP and map helpers; FoundationStereo depth → metric points |
| **#18** | **Main loop** | `select_keyframes()` and `reconstruct(frame_ids, mode, scale_source, fusion, points_source)` |
| #19, #21, #21b | Output | `save_and_report()` (TUM trajectories, `map.ply`, metrics vs. ground truth); `view_map()`, voxel view `get_voxel_grid()` |
| unnumbered, #22 | Early experiments | Scale source (DUSt3R vs. FoundationStereo), ICP gate sizes, submap size, Kalman vs. gain fusion |
| #23–#30 | Diagnosis | ICP vs. IMU against ground truth (`check_icp`), frames where DUSt3R fails, maps from ground-truth poses (`map_accuracy`), ablations on points source × `rot_gain` |
| #31–#32 | Best setup | Final configuration on all frames of V1_01 |
| #33–#34 | Runtime | Per-frame network timing (batch 1, no cache) and loop latency report |
| #35–#39 | Generalization | Final pipeline on the chosen dataset with its preset (`evaluate`); frames next to the map; one table of all saved sequences; recover a finished run from Drive |
| #40–#43 | Dynamic objects | Mask R-CNN detections (cached); the motion check (`dynamic_filter`); three KITTI 07 runs; report figures |
| #44 | IMU only | IMU + ICP vs. `mode='imu_only'` on V1_01; error-vs-time plot |

`reconstruct()` options:

| Argument | Values |
|---|---|
| `mode` | `imu+icp` (full pipeline), `imu_only` (dead reckoning), `icp_identity` / `icp_constvel` (ICP without the IMU), `gt` (map from ground-truth poses: upper bound on map quality) |
| `points_source` | `foundation` (final) or `dust3r` (DUSt3R depth × per-frame scale) |
| `scale_source` | `foundation`, `sgbm` or `dust3r`: where the metric scale for DUSt3R points comes from |
| `fusion` | `gain` (final) or `kalman` (`src/recon/imu/kalman.py`) |

---

## Setup and running

The notebook runs on **Google Colab** with a GPU (developed on a T4). All code, weights, datasets, caches
and results live in one Drive folder:

```
MyDrive/CSE527_Project/
├── code/        # dust3r/ and FoundationStereo/ (cloned by the notebook), src/ (upload this repo's src/ here)
├── weights/     # DUSt3R, FoundationStereo checkpoints, torch hub (Mask R-CNN)
├── datasets/    # euroc/<seq>/mav0, kitti/..., penncosyvio/... (all in EuRoC layout)
├── cache/       # per-frame disparities, DUSt3R outputs, detections (<seq>_rect512/)
└── results/     # one folder per run
```

1. Upload this repository's `src/` folder to `MyDrive/CSE527_Project/code/src/`.
2. Open `dust3r_smoke_test.ipynb` in Colab with a GPU runtime.
3. Run #1–#3 (Drive, DUSt3R clone, `pip install roma einops trimesh huggingface-hub open3d evo`).
4. In #4, set `DATASET` (`'euroc'`, `'kitti'` or `'penncosyvio'`) and `SEQ`, for example `'V1_01_easy'`,
   `'2011_09_30_drive_0027'` or `'as'`. The first run downloads and converts the sequence; later sessions
   skip this (a `.complete` marker is checked).
5. Run #5–#9, #14, #16, #16b, #17, #17b, #18, #19 and #21, then the settings cell with the final
   configuration.
6. Run the sequence:
   - **EuRoC V1_01**: the best-setup cells (#31–#32), or
   - **any dataset**: #35, which applies the dataset preset and evaluates.

   Experiment sections (#40–#43 dynamic objects, #44 IMU only) state at the top which cells they need.

FoundationStereo runs at about 2 s per frame on a T4. Disparities are cached on Drive, so later runs of
the same sequence take only the CPU loop time.

**Main dependencies:** PyTorch, torchvision, OpenCV, Open3D, NumPy, SciPy, pandas, matplotlib, evo,
roma, einops, trimesh, omegaconf, huggingface-hub, gdown.

---

## Settings

### Final configuration (EuRoC V1_01)

| Setting | Value | Meaning |
|---|---|---|
| `points_source` / `scale_source` | `foundation` | FoundationStereo depth, metric by construction |
| `fusion` | `gain` | Pose from ICP, fixed-gain feedback into the state |
| `velocity_gain` | 0.5 | Share of ICP's position correction put into the velocity |
| `rot_gain` | 0.1 | Share of ICP's rotation correction used (mostly gyro) |
| `icp_max_trans`, `icp_max_rot_deg` | 0.15 m, 5° | Acceptance gate around the IMU prediction |
| `icp_rejected` | `skip` | Rejected frames are left out of the map; the IMU carries on |
| `submap_keyframes` | 35 | Frames in the ICP target submap |
| `min_depth`, `max_depth` | 0.2 m, 6 m | Depth range of the points used |
| `map_voxel`, `map_min_obs` | 0.02 m, 2 | Map resolution and the observations needed to keep a voxel |

### Dataset presets

`src/recon/datasets.py: PRESETS` scales only distances. The method is the same everywhere.

| Setting | EuRoC | KITTI | PennCOSYVIO |
|---|---|---|---|
| Depth range | 0.2–6 m | 1–60 m (FoundationStereo ≤ 25 m) | ≤ 8 m |
| `icp_voxel` / `normal_radius` | final values | 0.25 / 0.75 m | 0.08 / 0.25 m |
| `icp_max_corr` / `icp_tukey_k` | final values | 0.75 / 0.25 m | 0.25 / 0.08 m |
| Gate | 0.15 m / 5° | 0.75 m / 5° | 0.15 m / 5° |
| `submap_keyframes` | 35 | 10 | 35 |
| `map_voxel` | 0.02 m | 0.10 m | 0.04 m |

Why the depth limits differ: the stereo depth error grows as δz ≈ z²·δd / (fB). EuRoC and PennCOSYVIO
have fB ≈ 49 px·m (11 cm baseline), giving about 0.25 m error at 8 m. KITTI has fB ≈ 380 px·m (54 cm
baseline), giving about 0.5 m at 25 m.

---

## Outputs

`save_and_report()` writes one folder per run to `results/<SEQ>_<mode>_<scale_source>/`:

| File | Content |
|---|---|
| `traj_camera.txt`, `traj_body.txt` | Estimated trajectory (TUM format: `t x y z qx qy qz qw`) |
| `traj_groundtruth_body.txt` | Ground truth at the same timestamps |
| `map.ply` | Voxel map point cloud |
| metrics | RMSE, ATE, final error, drift %, map vs. laser scan (EuRoC) |

The experiment sections also write `results/dynamic/` (KITTI runs and figures) and
`results/imu_only/` (`summary.csv`, `error_vs_time.png`).

---

## Design history: DUSt3R to FoundationStereo

The first design used **DUSt3R** on each stereo pair. Its pointmaps have an arbitrary scale, so a
per-frame metric scale s = median(fB/d ÷ z_DUSt3R) was estimated, and map points were weighted by
DUSt3R's confidence. On V1_01 this ran into four problems, each with a fix:

| Problem | Fix |
|---|---|
| DUSt3R's scale drifts (3–8 m per unit) and its confidence collapses on repetitive patterns | FoundationStereo depth: 95–98 % valid pixels; map error with ground-truth poses 3 cm vs. 6 cm |
| A large ICP gate (0.5 m / 20°) lets wrong alignments kick the velocity | Tighter gate (0.15 m / 5°) and `velocity_gain` 0.5 |
| ICP's rotation is noisier than the gyro's | `rot_gain` 0.1 |
| Wrong ICP results still enter the map | Rejected frames are skipped (`icp_rejected='skip'`) |

The notebook keeps all of these runs (sections "Estimating scale using …", "Experiments with new parameter
values", "Kalman Filter Test", "Diagnosis"), so each step can be reproduced.

---

## Limitations

- **No loop closure or global optimisation.** Drift accumulates, and past poses and the map are never
  corrected.
- **No relocalisation.** After several rejected frames the IMU drifts past the gate, so even a correct
  ICP result gets rejected and tracking does not recover.
- **PennCOSYVIO fails.** Two causes:
  - Degenerate geometry: ground planes, corridors and walkways leave ICP poorly constrained along some
    directions.
  - A short baseline at walking speed: stereo depth noise is large compared with the ~5 cm motion per
    frame, and the Tukey cutoff (8 cm) gives far points zero weight.
- **Not real-time.** About 0.4 frames/s on a T4, dominated by FoundationStereo.
- **Simple motion check.** The dynamic-object check confuses parked cars with moving ones.

---

## Acknowledgements and licences

- **DUSt3R**: Wang et al., CVPR 2024, [naver/dust3r](https://github.com/naver/dust3r) (CC BY-NC-SA 4.0).
- **FoundationStereo**: Wen et al., CVPR 2025,
  [NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo) (NVIDIA licence,
  non-commercial research use only).
- **Mask R-CNN**: He et al., ICCV 2017; torchvision COCO weights.
- **IMU preintegration**: Forster et al., "On-Manifold Preintegration for Real-Time Visual-Inertial
  Odometry", IEEE T-RO 2017.
- **Datasets**: EuRoC MAV (Burri et al., IJRR 2016), KITTI (Geiger et al., IJRR 2013),
  PennCOSYVIO (Pfrommer et al., ICRA 2017).
- **Libraries**: Open3D (ICP, point clouds), evo (trajectory evaluation), OpenCV (rectification).
