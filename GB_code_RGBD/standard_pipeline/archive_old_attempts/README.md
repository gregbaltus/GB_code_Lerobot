# Archived calibration attempts

Everything in this folder was tried, run on real hardware, and
**abandoned** in favor of the autonomous joint-solve method now living at
the top of `standard_pipeline/` (`GB01_capture_calibration_poses.py` →
`GB05_diagnose_z_error.py`; see `../README.md` and `../CALIBRATION_METHOD.md`).
Kept here for reference and history, not maintained — internal file paths
may assume the old folder layout and would need adjusting to actually run
again.

## Attempt 1 — ChArUco hand-eye calibration (camera only)

`GB01_charuco_capture_poses.py`, `GB02_charuco_solve_calibration.py`,
`GB03_oakd_calib_validate.py`, `charuco_calib_common.py`, `charuco_capture/`
(captured frames + solved poses), `README-env.txt` (describes the separate
`charuco_calib` conda env this needed, since it used a different
opencv-contrib build than the rest of the project), `oakd_to_robot.npy`
(this attempt's solved camera extrinsic).

Standard `cv2.calibrateHandEye()` with a ChArUco board mounted on the hoe.
Got working end-to-end (self-consistency spread 43.7mm after several
rounds of debugging — wrong board geometry, `cv2.aruco.calibrateCameraCharuco`
removed in OpenCV 5.x, non-rigid board mount, wrong hand-eye method
(TSAI vs PARK), a fixed-orientation bug that fought `shoulder_pan`'s own
job of changing yaw). This calibration itself was fine — the problem was
the NEXT step (hoe-tip offset), which compounded error on top of it.

## Attempt 2 — Pivot ("touch") calibration for the hoe-tip offset

`GB04_hoe_tip_pivot_calibrate.py` (teleop-driven, abandoned after one run
— teleop backlash/lag made touching a fixed point precisely too noisy),
`GB05_hoe_tip_pivot_calibrate_manual.py` (hand-positioned instead of
teleop'd, run twice, still landed in a 49-66mm self-consistency spread),
`GB07_move_to_zero_for_measurement.py` (utility used to hold the arm at a
known FK pose for ruler measurement), `MesureHoe_Horizontal.png`,
`MesureHoe_verticale.png` (the user's own ruler-measurement photos),
`hoe_tip_offset.npy` (this attempt's solved offset), `GB06_hoe_tip_calib_validate.py`
(validation combining this offset with Attempt 1's camera calibration),
`Explication_angle_last_part_before_gripper1.png`,
`Explication_angle_last_part_before_gripper2.png` (diagrams from the
debugging discussion of this stage).

Classic "touch the same physical point from several wrist orientations,
solve for the fixed tool-tip offset" approach. **Confirmed wrong by
roughly 2x** via GB06 validation: the arm's wrist (not the hoe tip) ended
up on the clicked target, and a direct hand tape-measurement (~20cm,
wrist-area to real hoe tip) didn't match the solved offset (60.5mm) even
after accounting for the URDF's own known ~9.8cm `gripper_frame_link` leg.
A hypothesis (gripper-joint P-only control not holding firm against the
touch pressure, given a 10cm lever arm) was tried as a fix and still
didn't resolve it.

Also, this attempt **chained** on top of Attempt 1's camera calibration —
any error in the camera extrinsic silently propagated into the pivot
offset with no way to tell the two apart, which was part of the
motivation for the new joint-solve method replacing both attempts at once
(see `../CALIBRATION_METHOD.md` section 1, "solve them together").

## Supplementary tool — `capture_tilted_supplement.py`

Not really a separate "abandoned attempt" — this is a one-off helper to
the CURRENT pipeline's `GB01_capture_calibration_poses.py`, used once
during round 3 of the current method's own capture process, with a
relaxed IK `orientation_weight` to squeeze one extra tilted pose
(`frame_014` in `../captured_frames/`) past the position-residual safety
filter. Not needed to re-run the pipeline from scratch (`GB01` alone
already has adequate tilt diversity for the poses that do converge) — kept
here rather than at the top level simply to avoid implying it's a routine
step.
