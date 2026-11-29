# End-of-semester perception demo: plan

**Draft for the team to change.** A plan for showing what the CV team
built this semester, in about 15 minutes plus questions, to the rest of
the club. Date and room: *to be decided*.

The story to tell: **a camera frame goes in, and the robot learns where
the ball, robots and goalposts are on the floor, in meters, fast enough
to play.** Every segment shows one step of that, live where we can and
recorded where live is risky.

## Running order

| # | Segment | What the audience sees | Who | Time |
|---|---|---|---|---|
| 1 | The problem | One robot-camera frame, and the question "where is the ball, in meters?" | CV lead | 1 min |
| 2 | Detection | The model boxing ball, robots, goalposts and line crossings in RoboCup footage | detection-team | 3 min |
| 3 | How good is it | The visual test report: what it found, what it missed, and why | testing-deployment | 3 min |
| 4 | From pixels to meters | A ball on a taped floor mark, its projected position next to the tape measure | integration-team | 3 min |
| 5 | Fast and robot-ready | Frames per second, then the ROS 2 nodes publishing positions | integration + testing-deployment | 3 min |
| 6 | Anyone can rebuild it | The new-member guide, and who has run it | data-team | 1 min |
| | Questions | | everyone | 5 min |

Each subteam presents its own work, so everyone speaks and the audience
sees who to ask about what.

## Segment details

### 1. The problem (1 min)

Show one frame from the robot's point of view (a TORSO-21 test frame
works). Ask the audience where the ball is. People answer "over there",
but the robot needs "1.8 m ahead, 0.3 m left". That's the whole job.

### 2. Detection (3 min)

Run `multiclass_v2` over a folder of held-out test frames the model never
trained on, and flip through the annotated results:

```bash
python detection-team/inference/visualize.py data-team/datasets/multiclass_r180/images/test --weights detection-team/models/multiclass_v2.pt --out-dir detection-team/runs/demo
```

(`detection-team/runs/` is gitignored, so demo output never gets committed.)

Pick 8–10 good frames beforehand, including at least one with a tiny,
far-away ball. Say the numbers once: it finds **85%** of objects across
four classes, and every class is above the 80% target.

### 3. How good is it (3 min)

Open the visual report from
[the guide's Part 5](reproduction_guide.md#part-5-measure-how-good-the-model-is)
(green found, red false alarm, orange missed). Click **missed** and show
2–3 tiny balls. Being honest about the weak spot is more convincing than
a perfect-looking slide. Then one sentence on the safety net: every pull
request re-checks these scores automatically.

If there's time: the robustness table from
[testing-deployment-team's README](../README.md#robustness-tests) (what
lighting, blur and occlusion cost).

### 4. From pixels to meters (3 min)

**Plan A, live:** the calibrated See3CAM on the tripod at robot height,
pointed at the taped floor grid from the
[camera day checklist](camera_day_checklist.md). Place the ball on a
mark, show its projected position on screen, then read the tape measure
out loud. Then move it to the 2 m mark: "the milestone was within 30 cm
at 2 m; we got ___".

**Plan B, recorded:** the grid photos and the PASS/FAIL table from camera
day, shown as slides.

Plan A depends on two things that aren't done yet: camera day itself, and
`projection_demo.py` learning to ask a live camera for 1920×1200 (today
it only gets the right size from saved photos and videos). See
[Before the demo](#before-the-demo).

### 5. Fast and robot-ready (3 min)

1. Run the pipeline on a recorded clip and point at the rate it prints
   (target: 10 frames per second; a laptop does about 18–28):

   ```bash
   python integration-team/ros2_nodes/pipeline.py --source C:/demo/clip.mp4 --weights detection-team/models/multiclass_v2.pt --params integration-team/calibration/see3cam_24cug.yaml
   ```

2. Show the two ROS 2 nodes running, and `ros2 topic echo
   /perception/objects` scrolling real messages: class, confidence, x and
   y in meters. That's exactly what the robot's software will read. Setup:
   [the guide's Part 9](reproduction_guide.md#part-9-run-it-inside-ros-2).

### 6. Anyone can rebuild it (1 min)

Show the [reproduction guide](reproduction_guide.md)'s table of contents.
The strongest version of this segment: **a club member who isn't on the
CV team has followed it** before the demo, and says how long it took.

## Before the demo

| What | Owner | Needed for | Status |
|---|---|---|---|
| Camera day: calibration, mount, accuracy result | integration + testing-deployment | Segment 4, 5 | Waiting on the camera and checkerboard |
| `see3cam_24cug.yaml` committed | integration-team | Segment 4, 5 | After camera day |
| `projection_demo.py` asks a live camera for 1920×1200 | integration-team | Segment 4, plan A | Not started (small change) |
| A 1–2 minute clip recorded with the See3CAM | integration-team | Segment 5 | Camera day, Part 7 |
| Pick 8–10 frames for segment 2 | detection-team | Segment 2 | Not started |
| ROS 2 environment set up on the demo laptop | integration-team | Segment 5 | Works on Windows (Nov 28) |
| Someone outside the CV team follows the guide | data-team | Segment 6 | Not started |
| Full dry run on the demo laptop, in the demo room if possible | everyone | All | A few days before |

**Demo laptop:** one laptop with everything already downloaded: weights,
the test split, the ROS 2 environment and the recorded clip. Don't
depend on Wi-Fi.

**Record a backup.** During the dry run, screen-record segments 2, 4 and 5.
If anything fails live, play the recording and move on.

## What could go wrong

| Risk | Fallback |
|---|---|
| The camera won't open, or opens at the wrong size | Plan B for segment 4; the recorded clip for segment 5 |
| Live projection is visibly off | Say so, show the measured accuracy table instead, and explain what causes it. Honest beats polished |
| ROS 2 won't start on the day | Play the dry-run recording of segment 5 |
| A slow laptop drops below 10 frames per second | Use the ONNX model, or show the recorded rate |
| Running long | Cut the robustness table (3) and step 1 of segment 5 |
