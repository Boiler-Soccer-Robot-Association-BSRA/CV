# Camera day checklist

Everything to do in one session with the See3CAM, in order, so nothing has
to be redone. By the end you'll have a calibrated camera, its mount
measured, and a PASS or FAIL on the projection milestone (position error
≤ 0.3 m at 2 m).

This page is the **order of work and what to write down**. The detailed
how-to for each step lives in the guides it links to. Read them once
before the day; you don't need to memorize them.

**Plan for about 3 hours, with two people.** One person holds the board or
ball, the other runs the laptop. Most of the time goes into taping the floor
grid.

| Part | What | Time |
|---|---|---|
| 0 | Before the day: gear and files | (at home) |
| 1 | Set up the camera | 15 min |
| 2 | Calibration photos | 30 min |
| 3 | Run the calibration | 10 min |
| 4 | Tape the floor grid and measure the mount | 45 min |
| 5 | Accuracy check, part A (pixels) | 20 min |
| 6 | Accuracy check, part B (ball) | 30 min |
| 7 | While the camera is out: extras | 20 min |
| 8 | Before you pack up | 10 min |

Commands are written for **Windows PowerShell**, from the repo folder with
the venv active (`venv\Scripts\activate`). On a Mac or Linux, use `/`
instead of `\` and `~/` for your home folder.

---

## Part 0: Before the day

**Gear**

- [ ] The See3CAM_24CUG, its lens, and a USB-C cable to a **USB 3** port
- [ ] The tripod
- [ ] The checkerboard, printed at 100% and mounted flat
      ([CALIBRATION_GUIDE.md, Step 1](../../integration-team/calibration/CALIBRATION_GUIDE.md#step-1-print-the-checkerboard)).
      Measure one square with a ruler and write the size on the back.
- [ ] Masking tape, a marker, a tape measure of 3 m or more
- [ ] String with a small weight on the end (to find the spot under the lens)
- [ ] A phone with a level app (to measure the camera's tilt)
- [ ] The competition ball (the 10 cm one; see Part 6 if you only have the 14 cm one)
- [ ] A room with at least **3 m × 2.5 m** of clear, flat floor and even light

**On the laptop**

- [ ] `git pull` on `main`. You need `integration-team/calibration/capture.py`,
      which arrives with
      [PR #54](https://github.com/Boiler-Soccer-Robot-Association-BSRA/CV/pull/54).
      If it isn't merged yet, take the photos with e-con's e-CAMView app
      instead, and check them with `capture.py --check` once it is.
- [ ] `pytest` runs (a few `split.py` tests fail on Windows; that's known
      and doesn't matter here).
- [ ] `multiclass_v2.pt` downloaded from the
      [team drive](https://drive.google.com/drive/folders/1qa2ktrauYvNnrdFLqBTY9tBebvrS4sXG)
      (*Computer Vision › BSRA-CV › models*) into `detection-team\models\`.
- [ ] e-con's camera driver/app installed, if the camera needs it, so you
      can confirm the laptop sees the camera before the day.
- [ ] A folder for today's files **outside the repo**, e.g. `C:\camera_day\`.
      Photos never go into git.

---

## Part 1: Set up the camera

Follow [CALIBRATION_GUIDE.md, Step 2](../../integration-team/calibration/CALIBRATION_GUIDE.md#step-2-set-up-the-camera-and-tripod).
The short version:

1. Attach the lens. Focus it at about 2 m, the distance that matters most
   on the field. Then **lock the focus** (locknut or a dab of glue). From
   here on, don't touch the lens: turning it undoes the calibration.
2. Put the camera on the tripod and tape the cable to a leg.
3. Close every other app that might use the camera (e-CAMView, Teams, the
   Camera app). Windows lets only one app use a camera at a time.

**You'll know it worked when** the live preview in Part 2 opens at
1920×1200.

---

## Part 2: Calibration photos

```powershell
python integration-team\calibration\capture.py C:\camera_day\calibration_photos --width 1920 --height 1200
```

If it says the camera won't give 1920×1200, or the preview is very slow,
add `--backend dshow --fourcc MJPG`. If you see the laptop's own webcam,
add `--device 1`.

**The tripod stays still; the board moves.** Hold the board still and press
SPACE. The tool only saves photos it can use. Aim for **25 photos**:

- [ ] Every square of the 3×3 map on screen has turned green
      (corners and edges matter most: this wide lens bends the picture most there)
- [ ] Some close (the board fills a third of the picture or more)
- [ ] Some far (the board is small)
- [ ] Some tilted left, right, up and down

Press `q` when done. It prints what's still missing. Keep going until it
says the set looks good.

**Write down:** how many photos were saved.

---

## Part 3: Run the calibration

Use the square size you **measured** in Part 0, in millimeters:

```powershell
python integration-team\calibration\calibrate.py C:\camera_day\calibration_photos --output C:\camera_day\camera_params.yaml --square-mm 35.0
```

**Good result:** reprojection error **under about 0.5 px**, and most photos
used.

**If it's higher:** delete the blurry photos, add more near the corners,
and run it again. [CALIBRATION_GUIDE.md, Step 5](../../integration-team/calibration/CALIBRATION_GUIDE.md#step-5-check-the-result)
lists further fixes. Don't move on until it's under 0.5 px: every later
number depends on it.

**Write down:** reprojection error, photos used.

---

## Part 4: Tape the grid and measure the mount

Follow [floor_grid/README.md, "Setting up"](../benchmarks/floor_grid/README.md#setting-up).
It has the 13-point layout and how to keep it square. Two things are easy
to get wrong:

1. **Set the tripod to the robot's camera height and tilt** before taping.
   If nobody knows them yet, choose something robot-like (about 0.45 m
   high, tilted 20° down) and write down what you chose.
2. **Measure the mount carefully.** It matters as much as the calibration:
   1° of tilt or 2 cm of height off moves a point at 2 m by about 6 cm.
   - Height: tape measure from the floor to the **center of the lens**.
   - Tilt: put the phone's level app on the camera's flat top. "Pitch" is
     degrees tilted **down**.
   - Check the camera isn't rolled sideways (the level app again). If it
     is, level it rather than measuring it.

Add what you measured to the end of `C:\camera_day\camera_params.yaml`:

```yaml
mount:
  height_m: 0.45   # floor to lens center
  pitch_deg: 20.0  # tilted down
  roll_deg: 0.0
  yaw_deg: 0.0
  x_m: 0.0
  y_m: 0.0
```

**Quick check before measuring anything:** take one photo of the taped
grid and draw the projected floor grid over it. Save the photo, then:

```powershell
python integration-team\geometry\projection_demo.py --source C:\camera_day\grid.png --params C:\camera_day\camera_params.yaml --no-detect --save C:\camera_day\grid_check.png
```

Open `grid_check.png`. The drawn lines every 0.5 m should land on your
tape. If they're clearly off, re-measure height and tilt now.

(Use a saved photo, not `--source 0`. The demo doesn't ask the camera for
1920×1200, so the live picture comes at the wrong size and positions are
wrong.)

**How to save that photo:** run `capture.py` into a second folder, point
it at the grid, and press SPACE. If it won't save because there's no board
in view, use e-CAMView at 1920×1200, saved as PNG.

**Write down:** height, tilt, and whether the drawn lines match the tape.

---

## Part 5: Accuracy check, part A (pixels)

This checks the calibration, the mount and the projection math together.
Follow [floor_grid/README.md, Part A](../benchmarks/floor_grid/README.md#part-a-pixel-mode-checks-calibration-mount-and-projection):

1. Use the grid photo from Part 4. **Don't move the camera** from now
   until Part 6 is done.
2. Open it in Paint. The cursor's pixel position shows in the bottom-left.
   For each tape cross, write its center's pixel into the `u` and `v`
   columns of
   `testing-deployment-team\benchmarks\floor_grid\reference_points_pixel.csv`.
3. Run:

```powershell
python testing-deployment-team\benchmarks\projection_accuracy.py testing-deployment-team\benchmarks\floor_grid\reference_points_pixel.csv --params C:\camera_day\camera_params.yaml
```

**Good result:** `PASS`, with the 2 m row well under 0.3 m.
**If it fails:** the [Reading the result](../benchmarks/floor_grid/README.md#reading-the-result)
table says what each pattern of error means. Usually it's tilt or height.

**Write down:** PASS/FAIL, worst error near 2 m, average error per distance band.

---

## Part 6: Accuracy check, part B (ball)

This checks the whole chain: the detector finds the ball, and projection
turns it into a floor position. Follow
[floor_grid/README.md, Part B](../benchmarks/floor_grid/README.md#part-b-detection-mode-checks-detect--project-the-week-9-prototype):
put the ball on each of the 7 listed crosses, step out of view, and save
a photo named as in `reference_points_ball.csv` (`ball_C050.jpg`, ...) in
`testing-deployment-team\benchmarks\floor_grid\photos\`.

```powershell
python testing-deployment-team\benchmarks\projection_accuracy.py testing-deployment-team\benchmarks\floor_grid\reference_points_ball.csv --params C:\camera_day\camera_params.yaml --weights detection-team\models\multiclass_v2.pt
```

The script assumes the **10 cm ball** (5 cm radius). With the 14 cm ball,
distances come out a few centimeters too long. Note which ball you used.

**Good result:** `PASS`.
**If part A passed but part B fails:** the problem is the detector's box,
not the geometry. Look at the photos with
`detection-team\inference\visualize.py`.

**Write down:** PASS/FAIL, worst error near 2 m, which ball.

---

## Part 7: While the camera is out

Each of these saves another session later. Do as many as there's time for.

- [ ] **A short video for the demo and the robustness tests.** Record 1–2
      minutes at 1920×1200 with e-CAMView: the ball rolling, people walking
      through the view, the camera panned and tilted a little, and if you
      can, a second floor or background. The Week 10 robustness tests still
      lack real camera footage for "camera angle" and "different
      fields". Put it on the team drive, not in git.
- [ ] **The pipeline on that video.** This checks the full
      detect → project path runs at the 10 Hz target on this laptop:

      ```powershell
      python integration-team\ros2_nodes\pipeline.py --source C:\camera_day\clip.mp4 --weights detection-team\models\multiclass_v2.pt --params C:\camera_day\camera_params.yaml
      ```

      (Use the recorded file. `pipeline.py` doesn't ask a live camera for
      1920×1200 either, so a live `--source 0` stops with a resolution error.)
- [ ] **Photos of the board at an angle.** Hold the checkerboard at 2 m
      at a few angles and save the photos. This is spare data in case the
      calibration needs redoing with a different lens model.

---

## Part 8: Before you pack up

- [ ] Copy `C:\camera_day\` (photos, `camera_params.yaml`, video) to the team
      drive. Name the folder with today's date.
- [ ] Fill in the log below and post it in the group chat.
- [ ] Take a photo of the setup (tripod, tape grid) for the docs.
- [ ] Don't change the lens or focus after today, or the calibration has to
      be redone.

**What goes in a pull request** (one PR, on a branch like
`integration-team/first-calibration`):

- `camera_params.yaml` → `integration-team/calibration/see3cam_24cug.yaml`.
  It holds numbers only, so it's fine in git.
- The filled-in `reference_points_pixel.csv`
- The results, recorded in the
  [Projection accuracy check](../README.md#projection-accuracy-check)
  section and the projection row of `docs/milestones.md`
- Not the photos or the video: they go on the drive

---

## Log

Copy this into the group chat (or the PR) and fill it in as you go.

```
Camera day: ____-__-__   People: __________
Camera: See3CAM_24CUG, lens: ________, resolution: 1920x1200
Board: 9x6 inner corners, measured square: ____ mm

Calibration: ___ photos saved, ___ used, reprojection error ____ px
Mount: height ____ m, tilt ____ deg down, roll ____ deg
Grid overlay matches tape: yes / no

Part A (pixels): PASS / FAIL, worst error near 2 m ____ m
  by distance: 0-1 m ____  1-2 m ____  2-3 m ____
Part B (ball, __ cm): PASS / FAIL, worst error near 2 m ____ m
Pipeline on recorded video: ____ frames/s

Problems / surprises:
Files on the drive at:
```
