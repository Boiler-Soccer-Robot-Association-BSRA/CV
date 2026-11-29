# Rebuilding our perception system, start to finish

Welcome. This guide walks you through everything the CV team built this
semester, in the order it fits together, so that by the end you've run
every piece yourself on your own laptop. It isn't a reference manual:
each step tells you *why* it exists, what to run, and how to tell it
worked, then links to the detailed docs if you want to go deeper.

You don't need to understand computer vision to follow it. If a word is
unfamiliar, check the [Glossary](../../GLOSSARY.md).

**How long it takes:** a first pass through Parts 1–5 takes an afternoon,
most of it waiting for downloads. The later parts are shorter. You can
stop after any part; each one ends at a working state.

| Part | You'll end up with | Time | Needs |
|---|---|---|---|
| [1. Set up your laptop](#part-1-set-up-your-laptop) | A working Python environment | 30 min | Internet |
| [2. The big picture](#part-2-the-big-picture-5-minutes) | A mental map of the system | 5 min | Nothing |
| [3. Run the trained model](#part-3-run-the-trained-model-on-a-picture) | Boxes drawn around a ball and robots | 15 min | Team drive access |
| [4. Get the dataset](#part-4-get-the-dataset) | 5.7 GB of labeled RoboCup images, split for testing | 1 hour | ~15 GB free disk |
| [5. Measure the model](#part-5-measure-how-good-the-model-is) | The model's official scores, reproduced | 20 min | Part 4 |
| [6. Train a model](#part-6-train-your-own-model-optional) (optional) | Your own trained detector | 2–3 hours | A Google account |
| [7. Pixels to floor positions](#part-7-from-pixels-to-positions-on-the-floor) | Positions in meters, from a picture | 20 min | Nothing extra |
| [8. Run the whole pipeline](#part-8-run-the-whole-pipeline) | Frames → detect → position, at 10+ frames per second | 15 min | Part 3 |
| [9. Inside ROS 2](#part-9-run-it-inside-ros-2) (optional) | The pipeline publishing robot messages | 1 hour | Part 8, ~4 GB free disk |
| [10. Speed and export](#part-10-speed-and-onnx-export) | Speed numbers, a faster model file | 15 min | Part 3 |

When you're done, [Your first contribution](#your-first-contribution)
covers how to change things, and [When you're stuck](#when-youre-stuck)
covers the problems people actually hit.

---

## Part 1: Set up your laptop

**Why:** everyone uses the exact same package versions, so a result on
your laptop means the same thing as a result on anyone else's.

You need **Python 3.12** and **git**. On a Mac: `brew install python@3.12`.
On Windows: install Python 3.12 from python.org (tick "Add python.exe to
PATH"), and [Git for Windows](https://git-scm.com/download/win).

Then get the code and set it up.

**Mac or Linux:**

```bash
git clone https://github.com/Boiler-Soccer-Robot-Association-BSRA/CV.git BSRA-CV
cd BSRA-CV
./scripts/setup.sh
source venv/bin/activate
```

**Windows (PowerShell):** `setup.sh` is Mac/Linux only, so do its steps
by hand:

```powershell
git clone https://github.com/Boiler-Soccer-Robot-Association-BSRA/CV.git BSRA-CV
cd BSRA-CV
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

If PowerShell refuses to run `activate` ("running scripts is disabled"),
run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try
again.

**Every time you open a new terminal**, activate the environment again
(`source venv/bin/activate`, or `venv\Scripts\activate` on Windows). Your
prompt starts with `(venv)` when it's active. Forgetting this is the most
common cause of "module not found" errors.

**Check it worked:**

```bash
python scripts/quickstart.py
pytest
```

`quickstart.py` downloads a small stock model (about 6 MB) the first
time and prints a few detections from a sample photo. `pytest` runs the
whole team's tests: they should all pass. **On Windows, about 14 tests
in `test_split_augment.py` and `test_training_pipeline.py` fail.** That's
known and harmless: they need symbolic links, which Windows doesn't
allow by default (see [Part 4](#part-4-get-the-dataset)).

---

## Part 2: The big picture (5 minutes)

The robot has one camera. Our job is to turn each camera frame into "the
ball is 1.8 m ahead and 0.3 m to the left" for the rest of the robot's
software. That happens in four stages, and each subteam owns part of it:

```
camera frame ──> detector ──> boxes in the picture ──> projection ──> positions on the floor ──> ROS 2 message
               (detection-team)    "ball at pixel (812, 640)"   (integration-team)   "ball at x=1.8 m, y=0.3 m"   (integration-team)

trained on data-team's labeled images; measured and sped up by testing-deployment-team
```

- **data-team** prepares the training pictures: a public dataset of
  RoboCup images called TORSO-21, split into training and test sets.
- **detection-team** trains a YOLO model on those pictures. Our model,
  `multiclass_v2`, finds four kinds of things: ball, robot, goalpost and
  field-line crossings ("landmarks").
- **integration-team** turns a box in the picture into a position on the
  floor, using measurements of the camera, and packages it all for ROS 2,
  the software framework the robot runs.
- **testing-deployment-team** measures how good and how fast each piece
  is, and makes sure changes don't quietly make things worse.

The data passed between stages is defined once, in
[`shared/types.py`](../../shared/types.py). [ARCHITECTURE.md](../../ARCHITECTURE.md)
has the details, including a table of what's working today.

---

## Part 3: Run the trained model on a picture

**Why:** this is the core of the system, and seeing it work makes
everything else make sense.

Model files are too big for git, so they live on the
[team drive](https://drive.google.com/drive/folders/1qa2ktrauYvNnrdFLqBTY9tBebvrS4sXG).
Ask the CV lead for access if you can't open it. Download
`multiclass_v2.pt` from *Computer Vision › BSRA-CV › models* and put it
in `detection-team/models/` (git ignores that folder, so it won't be
committed by accident).

Then run it on the sample picture:

```bash
python detection-team/inference/visualize.py detection-team/training/test-images/street_test.jpg --weights detection-team/models/multiclass_v2.pt
```

It saves a copy of the picture with boxes drawn on it and prints where it
saved it. Open that file. A street photo isn't a soccer field, so don't
expect much. Once you have the dataset (Part 4), point it at a folder of
real RoboCup frames instead, like
`data-team/datasets/multiclass_r180/images/test`, and you'll see the
ball, robots and goalposts boxed.

**Using the detector in your own code** is three lines. See
[detection-team's "Using the detector"](../../detection-team/README.md#using-the-detector).

---

## Part 4: Get the dataset

**Why:** to measure the model (Part 5) or train one (Part 6), you need
the labeled pictures it was trained and tested on.

```bash
python data-team/scripts/download.py --subset reality
```

This downloads about **5.7 GB** of real-world RoboCup images into
`data-team/datasets/TORSO-21/`. Leave it running; it can take an hour on
slow Wi-Fi.

Next, split the images into training, validation and test sets **exactly
the way the team did**, so your scores are comparable with ours:

```bash
python data-team/scripts/split.py --classes ball robot goalpost landmark --move-to-test 180 --out data-team/datasets/multiclass_r180
```

**On Windows, add `--copy`** at the end. By default the split links to
the images instead of copying them (to save space), and Windows only
allows links with Developer Mode on. `--copy` uses about 6 GB more disk
instead.

**Check it worked:** the last line prints a **fingerprint**. It should be
`bb73dce2c8105037`. The same fingerprint means exactly the same split as
everyone else; a different one means something differs (an old download,
a changed option), and your numbers won't match the team's.

*Why "recording 180"?* The images come from separate video recordings,
and a model can't be fairly tested on frames from a recording it trained
on. `--move-to-test 180` keeps one more recording out of training, chosen
because it has many small, far-away balls, the hardest case. The full
story is in [data-team's splits doc](../../data-team/docs/splits-and-augmentation.md).

---

## Part 5: Measure how good the model is

**Why:** "it seems to work" isn't enough. The team decides on models by
these numbers, and they're the targets in
[docs/milestones.md](../../docs/milestones.md).

```bash
python detection-team/training/eval.py detection-team/models/multiclass_v2.pt data-team/datasets/multiclass_r180/data.yaml --split test --conf 0.20 --report-dir detection-team/runs/eval/my_first_report
```

This runs the model over all 1,405 test pictures, which takes a few
minutes on a laptop CPU.

**Check it worked:** you should get **recall 0.853, precision 0.834**,
the numbers in [detection-team's results](../../detection-team/README.md#multiclass_v2-recording-180-held-out-for-testing).
In plain words: it finds 85% of the objects that are there, and 83% of
what it reports is real.

Then open `detection-team/runs/eval/my_first_report/index.html` in a
browser. It shows every test picture with what the model found next to
what it should have found: correct boxes in green, false alarms in red,
misses in orange. Click "missed" and scroll: you'll see why tiny,
far-away balls are the team's known weak spot.

**How this stays honest:** every pull request on GitHub re-scores the
model's saved answers on this test set and fails if recall drops by more
than 0.05. You don't have to do anything for that; it's described in
[the real-model regression gate](../README.md#real-model-regression-gate).

---

## Part 6: Train your own model (optional)

**Why:** to try an idea, like more training rounds or different
augmentation, and see if it beats `multiclass_v2`.

Training on a laptop takes hours and gets it very hot. Use Google Colab's
free GPU instead: open
[`detection-team/notebooks/train_on_colab.ipynb`](../../detection-team/notebooks/train_on_colab.ipynb)
in Colab, choose *Runtime → Change runtime type → GPU*, pick a config and
*Run all*. It downloads the data, builds the split, trains, evaluates and
saves everything to your Google Drive. If Colab disconnects, run it again
and it picks up where it left off.

The rules that keep experiments comparable:

- **One config file per experiment.** Copy a file in
  `detection-team/configs/`, give it a new `name`, and change that copy.
  The config is the full record of what you did.
- **Compare on the same test split** (same fingerprint as Part 4).
- **Report recall and precision together.** One alone can be gamed.

Details: [detection-team's "Training a model"](../../detection-team/README.md#training-a-model)
and [Training on Google Colab](../../detection-team/README.md#training-on-google-colab).

---

## Part 7: From pixels to positions on the floor

**Why:** the robot doesn't care that the ball is at pixel (812, 640). It
needs "1.8 m ahead, 0.3 m left". Projection works that out from the
camera's position and angle.

The idea: if you know how high the camera is and how far it tilts down,
each pixel below the horizon points at exactly one spot on the floor.
**Calibration** first measures how the camera's wide lens bends the
picture, so that pointing is accurate even near the edges. Projection
lives in
[`integration-team/geometry/projection.py`](../../integration-team/geometry/projection.py),
and its docstring explains the conventions (x forward, y left, in
meters).

**Try it with your laptop's webcam.** Point the webcam at the floor, tilt
it down, and roughly measure its height:

```bash
python integration-team/geometry/projection_demo.py --source 0 --height 0.75 --pitch 30 --hfov-deg 70 --no-detect
```

Change `--height` (meters) and `--pitch` (degrees tilted down) to match.
It draws lines on the floor every 0.5 m. Click anywhere to print that
spot's position. Put a tape mark 1 m away and see how close the drawn
line lands. Without calibration it's approximate, which is fine for
getting the idea.

**With the real robot camera**, calibration and an accuracy check against
a taped floor grid come first. That's a one-afternoon job, written up
step by step in the [camera day checklist](camera_day_checklist.md).

---

## Part 8: Run the whole pipeline

**Why:** this is the system working end to end: frames in, floor
positions out, as fast as the robot needs (the target is 10 frames per
second).

You need two things: the model from Part 3, and a **camera file**, which
says how the camera bends the picture and where it's mounted. Until our
camera is calibrated, make practice ones:

```bash
python scripts/make_practice_files.py
```

This writes a made-up camera file (a camera 0.5 m up, tilted 20° down)
and 30 test frames resized to match it, into `detection-team/runs/practice/`.
Git ignores that folder. If you skipped Part 4, it uses the one sample
photo instead, which works just as well for this.

Then run the pipeline:

```bash
python integration-team/ros2_nodes/pipeline.py --source detection-team/runs/practice/frames --weights detection-team/models/multiclass_v2.pt --params detection-team/runs/practice/example_camera.yaml --loop --frames 300
```

It plays the frames over and over (`--loop`) for 300 frames, printing
what it found with each object's floor position, like
`ball 0.81 at (+1.85, +0.30) m`: 1.85 m ahead, 0.30 m to the left. At the
end it prints the rate, for example `18.0 Hz (meets the 10 Hz target)`.
Without `--loop` and enough frames, the time to load the model dominates
and the rate looks misleadingly low.

The positions are **examples, not real**: the frames came from other
teams' robots and the camera file is made up. The pipeline is the real
one, though. With our calibrated camera's file and its frames, the same
command gives real positions.

---

## Part 9: Run it inside ROS 2

**Why:** ROS 2 is how the robot's programs talk to each other. Our two
programs ("nodes") are the camera node, which publishes frames, and the
perception node, which publishes one message per object found. The robot
software reads those messages.

This part is optional for most members. ROS 2 is normally a big
Linux-only install, but the repo comes with a recipe that puts ROS 2
Jazzy, and everything our nodes need, into one folder inside the repo.
It needs no admin rights and works the same on Windows, Mac and Linux.
It uses a tool called **pixi**.

**1. Install pixi** (once per laptop):

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"`
- Mac or Linux: `curl -fsSL https://pixi.sh/install.sh | sh`

Then close and reopen your terminal.

**2. Install ROS 2 and build the team's messages:**

```bash
cd integration-team/ros_ws
pixi install      # about 3 GB, into integration-team/ros_ws/.pixi/
pixi run build    # builds the team's message definitions
```

On **Windows**, the build needs Microsoft's C++ compiler: install
[Visual Studio](https://visualstudio.microsoft.com/) (Community is free)
with the "Desktop development with C++" option, and run `pixi run build`
from the **Developer PowerShell for VS**, found in the Start menu. You only
need it for this one command.

You should see `Summary: 1 package finished`.

**3. Run the two nodes.** Open two terminals. In each, go to
`integration-team/ros_ws`, run `pixi shell`, then load the build
(`install\setup.bat` on Windows, `source install/setup.bash` on Mac or
Linux), then go back to the repo root (`cd ../..`).

```bash
# terminal 1: play the practice frames from Part 8, as if they came from the camera
python integration-team/ros2_nodes/camera_node.py --ros-args -p source:=detection-team/runs/practice/frames -p loop:=true -p fps:=15.0

# terminal 2: detect, project, publish
python integration-team/ros2_nodes/perception_node.py --ros-args -p weights:=detection-team/models/multiclass_v2.pt -p camera_params:=detection-team/runs/practice/example_camera.yaml
```

Stop each with Ctrl+C.

**Check it worked:**

- The perception node prints a line every few seconds, like
  `15.0 frames/s, 6208 objects published so far`. That's the rate that
  matters; the target is 10 frames/s.
- In a third terminal (with `pixi shell` and the build loaded),
  `ros2 topic echo /perception/objects` shows the messages: a class name,
  a confidence and a position in meters.
- `ros2 topic hz /perception/objects` shows a much higher number than the
  frame rate. That's expected: it counts **messages**, and each object in
  a frame is its own message.

On the CV team's first run (a Windows laptop with an Intel Core Ultra 7,
full 1920×1200 frames, both nodes on the same CPU), the perception node
kept up with the camera node at about 20 frames/s.

More about the nodes and their settings:
[integration-team's "ROS 2 nodes"](../../integration-team/README.md#ros-2-nodes).

---

## Part 10: Speed and ONNX export

**Why:** the robot's computer is smaller than a laptop, so speed matters.
ONNX is a portable model format that many robot computers run well. It
gives the same results as the original `.pt` file, but whether it's
faster depends on the machine. On the team's MacBook it ran about a third
faster; on a Windows laptop with an Intel Core Ultra 7 it was a little
*slower*. That's why we measure instead of assuming.

These tools need a few extra packages first:

```bash
pip install -r testing-deployment-team/requirements.txt
python testing-deployment-team/deployment/export_onnx.py detection-team/models/multiclass_v2.pt --output detection-team/models/multiclass_v2.onnx --dynamic
python testing-deployment-team/benchmarks/inference_speed.py detection-team/models/multiclass_v2.pt detection-team/models/multiclass_v2.onnx
```

The first writes the ONNX file (`--dynamic` lets it take pictures of any
size, the same way the `.pt` does). If you have the dataset from Part 4,
add `--check data-team/datasets/multiclass_r180/data.yaml` and it also
scores both files on the test set to prove they agree. The second times
both files and prints milliseconds per frame and frames per second for
each. Pass the `.onnx` anywhere a `--weights` option takes the `.pt`. Results and options:
[Inference speed](../README.md#inference-speed) and
[ONNX export](../README.md#onnx-export).

---

## Your first contribution

1. **Make a branch** named `<your-subteam>/<what-you're-doing>`, like
   `data-team/fix-label-typo`. Never work directly on `main`.
2. **Make your change.** Keep a pull request to one idea; it's much
   easier to review, and if something breaks, easy to find.
3. **Before you push**, run what GitHub will run:

   ```bash
   ruff check .
   ruff format .
   pytest
   ```

4. **Open a pull request** on GitHub. The template asks what changed and
   how you tested it; answer in plain words. GitHub runs the checks
   automatically. Ask a teammate to look at it, especially if you touched
   another subteam's folder.
5. **Never commit** datasets, photos, model weights (`.pt`, `.onnx`) or
   your editor's settings folder. `.gitignore` catches most of them; if
   GitHub Desktop or `git status` shows a big file you didn't mean to
   add, don't commit it, and ask.

More in [CONTRIBUTING.md](../../CONTRIBUTING.md).

---

## When you're stuck

Ask in the group chat. Someone has probably hit it before, and a quick
question beats an evening stuck. When you ask, paste the command you ran
and the last ~20 lines of what it printed.

Problems people actually hit:

| What you see | What's going on | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` (or `ultralytics`, `yaml`) | The environment isn't active in this terminal | `source venv/bin/activate` (Mac/Linux) or `venv\Scripts\activate` (Windows), then try again |
| `running scripts is disabled on this system` (Windows) | PowerShell blocks `activate` by default | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `split.py` fails with `OSError` / "A required privilege is not held" (Windows) | Windows doesn't allow symbolic links | Add `--copy` to the `split.py` command |
| About 14 `pytest` failures in the split and training tests (Windows) | The same symbolic-link limit, in the tests | Known; safe to ignore |
| Your scores don't match the team's | A different split | Compare `split.py`'s fingerprint with Part 4's |
| `FileNotFoundError` for `multiclass_v2.pt` | The model isn't downloaded, or it's in the wrong folder | Put it in `detection-team/models/` (Part 3) |
| A command with `\` at the ends of lines fails in PowerShell | `\` continues a line on Mac/Linux, not in PowerShell | Put the command on one line, or use a backtick `` ` `` instead |
| Positions are way off with a real camera | The camera file is from a different camera, size or mount | The [camera day checklist](camera_day_checklist.md) |

**Who to ask:** the CV lead and Programming Director are listed in the
[README's Leadership section](../../README.md#leadership), and
[.github/CODEOWNERS](../../.github/CODEOWNERS) says who owns each folder.
