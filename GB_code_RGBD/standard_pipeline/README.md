# Standard (classical) pipeline — current state

Camera (OAK-D RGB-D, top-down) + `/dev/video2` (angled 2D, close-up) +
SO-101 arm with a hoe mounted on the gripper's jaw. This is the "no
imitation learning in the control loop" half of the paper's comparison;
see the IL pipeline in `../IL_pipeline/`.

## Pipeline (run in this order)

| Script | Purpose |
|---|---|
| `GB01_capture_calibration_poses.py` | Drives the arm through a list of hover poses, saving an OAK-D RGB frame + depth frame + achieved `gripper_frame_link` FK pose at each. Output: `captured_frames/`. |
| `GB02_solve_calibration.py` | Finds the hoe tip's pixel in each captured frame (automated white-blob segmentation, no human click), then jointly solves the OAK-D→robot extrinsic and the `gripper_frame_link`→hoe-tip offset via alternating least squares. Output: `oakd_to_robot.npy`, `hoe_tip_offset.npy`. |
| `GB03_validate_calibration.py` | Non-interactive validation: `--capture` grabs one OAK-D frame, `--move U V` converts a chosen pixel into a hoe-tip target using the solved calibration and moves there. Built for Claude's own hands-off testing (no human click needed). |
| `GB04_interactive_validate.py` | Same validation, human-facing: click a point in the live OAK-D view and the arm moves there. Also saves a `/dev/video2` photo after every click for visual confirmation (`test_outputs/`). |
| `GB05_diagnose_z_error.py` | Diagnostic tool (not part of routine recalibration): moves to a close and a far target back-to-back and captures `/dev/video2` photos of both, specifically to check for reach-dependent height (z) error. Keep around for future reach/accuracy investigations. |
| `GB06_capture_touch_calibration.py` | Optional, higher-quality alternative data source for calibration: click a target, then hand-position the arm (torque disabled) until the real hoe tip touches it, and press a key to record. No automated tip detection involved — you are the tip detector. Output: `captured_touch_poses/`. Not yet run on hardware (built 2026-12-10; user plans to try it). |
| `GB07_solve_calibration_with_touch.py` | Fits a calibration from `GB06`'s touch data (same ALS solve as `GB02`), reporting touch-alone / vision-alone / combined fits for comparison. Saves to `oakd_to_robot_touch.npy` / `hoe_tip_offset_touch.npy` — does **not** overwrite the live calibration; promote manually after reviewing residuals. |

**Not yet built**: a closed-loop `/dev/video2` visual servo for the final
approach, to correct the residual reach-dependent positioning error that
open-loop calibration + FK cannot fix (see "Known limitations" below and
`CALIBRATION_METHOD.md` section 6). This is the active next step — `GB06`/`GB07`
are a cheap complement to it (shrink the open-loop error the servo has to
correct), not a replacement.

## Data / output folders

- `captured_frames/` — the 15-pose dataset `GB01` produced and `GB02`
  consumes (RGB + depth + FK pose, 3 files per pose). Needed to re-run
  `GB02` without recapturing; not needed to run `GB03`/`GB04`/`GB05`.
- `captured_touch_poses/` — human-touch-confirmed dataset `GB06` produces
  and `GB07` consumes (RGB + depth + FK pose per point, plus
  `touch_pixels.npy` mapping each point to its clicked pixel).
- `test_outputs/` — transient photos/captures from validation and
  diagnostic runs (`GB03`/`GB04`/`GB05`). Safe to clear at any time; each
  script regenerates what it needs.
- `oakd_intrinsics.npy` — OAK-D's factory intrinsics, read once off the
  device. A hardware constant, not tied to any particular calibration
  attempt — reused by every script here unchanged.
- `oakd_to_robot.npy`, `hoe_tip_offset.npy` — the current, working
  calibration result (from `GB02`). Everything in this pipeline uses these.
- `oakd_to_robot_touch.npy`, `hoe_tip_offset_touch.npy` — `GB07`'s
  touch-data fit, saved separately so it can be reviewed before replacing
  the files above.

## Full method writeup

`CALIBRATION_METHOD.md` — how the automated tip detection and joint solve
work, the three capture rounds it took to get here, and the reach-dependent
z-bias investigation/fix (control-loop timeout, not a calibration error).

## Known limitations (current, as of 2026-12-10)

- Residual positioning error (~20-30mm, mostly horizontal) persists at
  farther reaches even after the z-bias fix, traced to real mechanical
  backlash/compliance the joint encoders can't see — not something more
  calibration-layer tuning can fix. The planned `/dev/video2` closed-loop
  servo is the intended fix (see above).

## Abandoned earlier attempts

See `archive_old_attempts/README.md` — ChArUco hand-eye calibration and
manual pivot-touch calibration were both tried first and abandoned (the
pivot offset was later confirmed wrong by ~2x via direct measurement).
Kept for reference/history, not part of this pipeline.
