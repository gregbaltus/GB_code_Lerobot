# Autonomous hoe-tip / OAK-D calibration — method notes

See `README.md` in this folder for the current pipeline map (which GB0X
script does what). This document is the detailed method writeup and
history; the earlier ChArUco/pivot attempts it refers to below now live in
`archive_old_attempts/`, not in this folder.

This folder's calibration replaces two earlier, separately-chained
attempts (ChArUco hand-eye calibration for the camera, then a manual
"pivot" touch-calibration for the hoe-tip offset). Both were tried on real
hardware and both left the hoe tip landing noticeably off-target (the
pivot calibration's offset turned out to be wrong by roughly 2x, confirmed
by a hand tape measurement). Rather than keep tuning either of those by
hand, this method derives **both unknowns from one set of poses, solved
together**, with no human clicking, teleop, or physical touching involved
— everything here is scripted motion + automated vision.

## 1. What's being solved for

Two unknown rigid quantities:

- **`camera_to_robot`**: the fixed 4x4 transform from the OAK-D's camera
  frame to the robot base frame (6 degrees of freedom: rotation +
  translation).
- **`offset`**: the fixed 3-vector from `gripper_frame_link` (the URDF's
  tool frame, computed by forward kinematics) to the real hoe tip,
  expressed in `gripper_frame_link`'s own local frame (3 degrees of
  freedom). This exists because the hoe is a rigid attachment mounted on
  the gripper's jaw, offset from the FK frame the robot's kinematics
  actually tracks.

Why solve them **together** instead of one after the other: the earlier
approach solved `camera_to_robot` first (ChArUco), then used the *result*
of that calibration as an input to solve `offset` (pivot calibration).
Any error in the first stage silently propagates into the second, and
there's no way to tell, from the second stage alone, whether a bad result
is its own noise or inherited error. Solving both from the same raw data
in one shot removes that chain.

## 2. Pipeline

### Step 1 — Pose capture (`GB01_capture_calibration_poses.py`)

The arm is driven through a list of hover points above the soil bin
(chosen in robot-base coordinates — no camera calibration is needed to
generate these, since inverse kinematics only needs a robot-frame
target). At each pose, once the arm settles:

- One OAK-D RGB frame is saved.
- One OAK-D depth frame is saved (millimetres, `uint16`, with `0` and
  `65535` as invalid-pixel sentinels — same convention used everywhere
  else in this project).
- The **actual achieved** `gripper_frame_link` pose is saved as a 4x4
  matrix, read from the live joint encoders *after* the move (not the
  commanded target) — so any IK/servo error in reaching the pose is
  already "baked into" the ground truth used for calibration, rather than
  being a hidden source of noise.

An IK-residual safety check skips poses the arm can't actually reach well
(threshold 25mm) before attempting them. Of 14 candidate poses, 9
survived and were captured (`frame_000`–`frame_008`).

### Step 2 — Automated hoe-tip pixel detection (no human click)

For each saved RGB frame, the hoe tip's pixel location is found
automatically rather than by a person clicking:

1. Convert to HSV and threshold for the glossy-white gripper/hoe plastic
   (high value, low saturation) **within an ROI restricted to the bin's
   dark soil interior** — this excludes the white plastic bin rim and an
   overexposed highlight strip near the top of the frame, both of which
   would otherwise be mis-segmented as part of the robot.
2. Morphological close/open to merge the gripper block and the hoe blade
   into one connected blob and remove small noise.
3. Take the largest contour, run PCA to find its long axis, and take the
   two extreme points along that axis.
4. Of those two points, the one closer to a fixed reference location (the
   area where the forearm always enters this static top-down frame, at
   the bottom of the image) is labelled the **base** (servo block); the
   other is the **tip**.

Every one of the 9 results was overlaid on its source frame and visually
checked by eye (see `annotated/` output from the analysis script) before
being used — this caught and fixed two early mistakes: the rim/highlight
contamination above, and a first attempt at distinguishing tip-from-base
by local blob width, which got the labelling backwards on 2 of 9 frames
and was replaced by the distance-to-entry-point rule.

### Step 3 — Joint solve (`GB02_solve_calibration.py`)

For each of the 9 poses:

- The tip pixel + a small-patch median depth reading is back-projected
  (via `cv2.undistortPoints` and OAK-D's factory intrinsics) into a
  camera-frame 3D point `c_i`.
- The saved pose gives `R_i`, `t_i` — the rotation and translation of
  `gripper_frame_link` in the robot base frame.

The two unknowns are solved by **alternating least squares**:

1. **Fix `offset`.** Compute, for every pose, where the tip *should* be
   in robot-frame coordinates if the current offset guess were correct:
   `target_i = t_i + R_i @ offset`.
   Then solve for the rigid transform (`R_cam`, `t_cam`) that best maps
   the camera-frame points `c_i` onto these targets, in closed form, via
   the Kabsch/Procrustes algorithm (SVD of the cross-covariance matrix,
   with a reflection-correction step — the standard closed-form solution
   for "best rotation + translation between two point sets", no
   iteration needed for this half).
2. **Fix `camera_to_robot`.** Map every camera point into robot-frame
   coordinates: `p_i = R_cam @ c_i + t_cam`. Now `t_i + R_i @ offset =
   p_i` is a *linear* equation in `offset` alone (`R_i` is known, `t_i`
   and `p_i` are known numbers) — stack all 9 poses into one `3n x 3`
   system and solve for `offset` with ordinary least squares
   (`np.linalg.lstsq`).
3. Repeat steps 1–2, feeding the new `offset` back into step 1. This
   converges in a handful of iterations (in practice, the offset stops
   changing to float precision well before 100 iterations, the loop's
   cap).

This is the same idea as hand-eye calibration's `AX = XB` formulation,
just extended with a second unknown (the offset) that couples into the
same residual.

### Step 4 — Validation (`GB03_validate_calibration.py`, `GB04_interactive_validate.py`)

`GB03_validate_calibration.py` is a non-interactive version of the same
click-to-move idea used throughout this project (`GB03`/`GB06`): capture
one fresh RGB+depth pair, convert a chosen pixel into a hoe-tip target
using the two solved unknowns, move there, and save a before/after image.
Built this way (instead of requiring a live human click) so the target
pixel could be chosen by Claude reading the saved image directly,
continuing the same "no human in the loop" approach as the capture step.

`GB04_interactive_validate.py` is the human-facing version — identical
control logic, but with the real click-a-point UI from the old (archived)
GB06 script, pointed at this pipeline's own calibration files
(`oakd_to_robot.npy`, `hoe_tip_offset.npy`) instead of the old,
now-archived pivot-calibration output.

## 3. Results so far

- Solved `offset` magnitude: **101.5mm** — close to the ~100mm estimate
  from the user's own tape measurement (hand-measured ~20cm from a
  landmark near the wrist to the real hoe tip, minus the URDF's known
  ~9.8cm `gripper_frame_link`-to-`gripper_link` offset). This agreement
  between two completely independent measurements is the strongest
  evidence so far that this offset is approximately correct, not just
  self-consistent.
- Per-pose residual (comparing, for each of the 9 capture poses, the
  tip position implied by vision+`camera_to_robot` against the tip
  position implied by FK+`offset` — these should agree if the joint
  solve is self-consistent): **mean 36.5mm, max 80.9mm** across the 9
  poses. For comparison, the two earlier methods landed in the same
  ballpark (43.7mm ChArUco spread, 49–59mm pivot-calibration spread) —
  this method is not yet obviously *tighter* by this internal metric, but
  unlike those methods, its result was confirmed visually correct on
  real hardware (see below), which neither earlier method achieved.
- Live validation, 2 points tested, both in the closer/middle part of
  the workspace: hoe tip landed visibly on an existing soil hole
  (reported error 5.0mm) and visibly next to a seedling leaf (reported
  error 4.3mm). In both cases the actual blade tip — not the wrist —
  was the part that ended up on target.

## 4. Chasing the far-reach accuracy question (rounds 2 and 3)

After the first validation (round 1, 9 poses, offset 101.5mm), the user
asked specifically whether accuracy could be improved for targets far
from the robot base. Two more capture rounds were run to investigate:

**Round 2** (12 poses: kept round 1's moderate-reach region, added 6
explicit far-reach poses out to x=0.39m): solved a noticeably different
offset (141.9mm) with a similar mean residual (31.6mm) but a worse max
(93.6mm, concentrated on one far-reach pose). Leave-one-out analysis
showed the solved offset swings by 40-50mm depending on exactly which
poses are included, even though the residual stays similarly small for
many different subsets — the signature of a poorly-conditioned fit
(multiple rotation+offset combinations explain the data almost equally
well) rather than one clearly-bad data point. Suspected cause: every
pose in both rounds 1 and 2 shared essentially the same relative tilt
(only yaw varied to track azimuth), starving the rotation part of the
joint solve of real orientation diversity — the same failure mode
ChArUco's own self-calibration hit earlier in this project when the
board always faced the camera the same way.

**Round 3** (15 poses total, across two capture scripts): tried to add
real orientation diversity by applying extra pitch/roll tilts on top of
the yaw tracking. This turned out to be hard on this specific rig —
large tilts (15-20deg) combined with many position targets made the IK
solver fail to converge at all (position residual exceeding the 25mm
safety filter), even after relaxing `orientation_weight` to let position
accuracy take priority. Only a handful of genuinely tilted poses survived
across two attempts (`GB01_capture_calibration_poses.py`'s built-in tilts on moderate-reach
points, plus a one-off `capture_tilted_supplement.py` (now in
`archive_old_attempts/`, not part of the routine pipeline) with a relaxed
`orientation_weight=0.35`). Far-reach poses were deliberately captured at
zero tilt throughout (they already have the least IK margin to spare).

Also added to `GB02_solve_calibration.py`: **automatic outlier trimming** — if
the single worst-residual pose is both >2.5x the median residual and
>50mm, it's dropped and the fit is re-run (reported transparently, not
hidden). This caught one genuinely inconsistent pose per round (frame 9
in round 2, frame 13 in round 3) and tightened the fit each time.

**Result**: with 14 of 15 poses (one trimmed as an outlier), round 3
solved an offset of **106.2mm** — much closer to round 1's 101.5mm and to
the user's own tape measurement than round 2's 141.9mm was — with a
residual spread of mean 32.4mm / max 52.4mm, better than both earlier
rounds' max (80.9mm, 93.6mm).

**Live validation at a genuinely far-reach point** (robot-frame reach
~0.43m, near this arm's practical limit): reported hoe-tip error **25.2mm
— visibly worse than the ~5mm seen at moderate reach**, and notably, the
IK solver's OWN forward-kinematics check (before any motion happened)
already showed a 29.8mm residual against the requested pose. That number
reflects the arm's own inverse-kinematics solution quality at
near-full-extension, independent of this calibration entirely — i.e. at
this reach, part of the error is the robot physically being unable to hit
the exact commanded joint configuration (backlash/compliance under its
own extended weight), not purely an unsolved calibration problem.

## 5. Current conclusion on far-reach accuracy

Three independent pieces of evidence now point the same way:
GB02's camera calibration (43.7mm spread), the pivot calibration (49-66mm
across its own attempts), and this method's own residuals (all landing in
the same 30-90mm range regardless of how the input data is structured)
all show SO-101 positioning error growing with reach/extension. Round 3's
IK-residual-before-moving number (29.8mm at ~0.43m reach, essentially 0mm
at the moderate-reach poses) is the clearest single piece of evidence that
a meaningful part of this is the **arm's own mechanical precision at
extension**, not something a better camera/offset calibration alone can
fix. The already-planned down-camera closed-loop visual servo (continuous
lateral correction during final approach, rather than one open-loop
FK-based move) is the intended fix for exactly this residual error and
remains the recommended next step for reach-dependent accuracy, rather
than further iterating on open-loop calibration alone.

**Note (2026-12-10, later the same day)**: the user reported the arm's
motion was fast enough to shake the box it's mounted on. All of this
folder's scripts (`GB01_capture_calibration_poses.py`, `capture_tilted_supplement.py`,
`GB03_validate_calibration.py`, `GB04_interactive_validate.py`) used a P-controller
gain of `KP=0.5` at 50Hz — large enough that a big joint-angle jump (e.g.
returning to zero from rest) was commanded almost as a single sudden
step rather than a gradual ramp. Lowered to `KP=0.15` (with `TIMEOUT`
raised from 5s to 12s, and fixed-duration moves like `move_to_zero`/
`move_to_rest` raised from 3s to 6s, so the gentler gain still has time to
converge) across all four scripts. Re-validated live afterward at the
same hole target used earlier: still landed correctly (7.5mm reported
error), just slower (~45s total run instead of the earlier faster pace).

For reference, all three capture rounds' raw frames are not preserved
(round 2's were overwritten by round 3's cleanup step before being
backed up; round 3's 15 frames are backed up in `round3_backup/`) — a
reminder for any future recapture to back up existing frames before
rerunning `GB01_capture_calibration_poses.py`, which clears `frame_*` files at startup by
design (to avoid the stale-frame-count bug documented earlier in this
project's plan).

## 6. Reach-dependent height (z) bias — confirmed, root-caused, and fixed

The user separately reported that the hoe tip looked correct in height at
close targets (almost touching soil) but hovered ~10cm above the soil at
far targets, and asked to confirm this via `/dev/video2` (a side/angled
webcam that can show vertical clearance, unlike OAK-D's straight-down
view).

**Confirmed** (`GB05_diagnose_z_error.py`): moved to one close target (reach
0.386m) and one far target (reach 0.436m), capturing a `/dev/video2`
frame after each. Close landed almost touching the soil (z-error +1.4mm);
far floated with a clearly visible gap (z-error +16.8mm) — both
numerically and visually confirmed, always floating high, never low.

**Root cause — NOT the calibration math.** Two checks ruled out the
camera/offset solve itself:
- Fitting a reach-vs-z-error line against the training data's own
  per-pose residuals gave a near-zero correlation (-0.037) — no
  reach-dependent trend in the data the calibration was built from.
- A pure IK/FK check (no hardware motion at all): computing what the IK
  solver's *own* solution would achieve for both the close and far target
  showed sub-millimetre z-residual at **both** reaches (-0.16mm close,
  -0.23mm far) — so the solved joint angles, if perfectly executed, would
  already put the tip at the right height regardless of distance.

That left only one candidate: the arm **physically not finishing its
move** before `p_control_to_target()` gave up. Far targets need bigger
joint swings; combined with the `KP=0.15` gain adopted earlier to stop
the mount shaking, big moves ramped too slowly to fully converge within
the 12s `TIMEOUT` and the loop printed "Timeout" rather than "Reached" —
leaving a directional shortfall in exactly the joints that extend/lower
the arm, which happens to show up as "not low enough," i.e. the tip
floating. This also explains why the training-data residuals showed no
such trend: those poses were captured with long, fixed-duration moves
that had time to settle, not a tight converge-or-timeout check.

**Fix**: `p_control_to_target()` now uses an adaptive two-stage gain —
stay at the slow `kp=0.15` while total error is large (preserves the
no-shake benefit for big moves), then switch to a faster `kp_fine=0.45`
once error drops under 15 degrees, so the move actually finishes
converging instead of crawling toward timeout (a bigger gain on an
already-small remaining error is still a small, non-violent step).
Applied to all five scripts in this folder that drive real motion
(`GB01_capture_calibration_poses.py`, `capture_tilted_supplement.py`
(archived, one-off tool), `GB03_validate_calibration.py`,
`GB04_interactive_validate.py`, `GB05_diagnose_z_error.py`).

**Re-validated live** (`GB05_diagnose_z_error.py`, same two targets): both
moves now report "Reached" (not "Timeout"), and the z-error is small and
essentially equal at both reaches — **close +3.4mm, far +1.3mm** (down
from +1.4mm vs +16.8mm). The `/dev/video2` images confirm it visually:
the hoe/gripper assembly sits right at the soil line at the far target
too, no visible gap. The reach-dependent height bias the user reported is
fixed.

(Total position error, dominated by X/Y rather than Z, is still ~22-24mm
at these reaches — consistent with the earlier IK-only check showing a
similar X/Y mismatch at both distances, essentially flat with reach. This
is the already-identified, reach-independent residual that the planned
down-camera closed-loop servo is meant to address next; it is a separate
issue from the z-bias just fixed.)
