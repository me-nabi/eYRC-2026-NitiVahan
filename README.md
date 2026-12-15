# Niti Vahan — Self-Driving in Simulation

**eYRC 2026-27 · e-Yantra, IIT Bombay**

A personal learning project. I wanted to see what it takes to make a small
car drive itself from a single camera, so I worked through the **Niti Vahan**
theme of the e-Yantra Robotics Competition (eYRC) 2026-27 on my own, from the
first geometry exercise up to a full autonomous lap in CoppeliaSim.

The project covers the **simulation stage only**. There is no physical robot
here: everything runs in CoppeliaSim, and the vehicle sees the world only
through its own camera.

What the car learns to do, task by task:

- steer with proper **Ackermann geometry**
- **detect lanes** and hold the centre of its lane
- **read traffic signs** (Hospital, School, Speed 40, Parking) and spot obstacles
- **park itself** in a bay using an ArUco marker
- put it all together in **one lap**: stop at a pickup point, slow down in a
  speed zone, change lane round obstacles, and park

---

## Demo

https://github.com/user-attachments/assets/ba958484-b26f-47ec-b5e7-d2df38030a55

**A full lap of the hardest arena** (1 min 27 s). The window at the
top left is the car's own camera, with its live sign, obstacle and ArUco
detections, and the simulation time, speed and steering angle. The car halts
at the Hospital pickup point, slows down in the Speed 40 zone, changes lane
round the obstacles, and finishes parked in the bay.

The demo was recorded with an earlier version of the Task 3 code. The current
`task3/task3.py` is being rebuilt step by step (see [Progress](#progress)).

---

## What I learned along the way

| Topic | Where |
|---|---|
| Ackermann steering: turning one steering angle into two wheel angles | [task1a](task1a/) |
| Path tracking with a feedback controller | [task1b](task1b/) |
| Lane detection with OpenCV: colour masks, a bird's-eye (inverse perspective) view, line fitting | [task1c](task1c/), [task2a](task2a/) |
| Stanley steering control in metric units | [task2a](task2a/) |
| Recognising signs by shape, colour and template matching; finding obstacles | [task2b](task2b/) |
| Pose from an ArUco marker, and planning a parking manoeuvre | [task2c](task2c/) |
| Joining everything into one state machine that drives a full lap | [task3](task3/) |

## Progress

| Task | What it does | Code | Status |
|---|---|---|---|
| [1A](task1a/) | Ackermann wheel angles from one steering angle | `ackermann_steering.py` | Done |
| [1B](task1b/) | Follow a recorded path | `path_tracking.py` | Done |
| [1C](task1c/) | Lane detection on recorded camera clips | `lane_detection.py` | Done |
| [2A](task2a/) | Lane following in the arena | `task2a.py` | Done |
| [2B](task2b/) | Sign and obstacle detection on still images | `sign_obstacle_detection.py` | Done |
| [2C](task2c/) | Parking in a bay from an ArUco marker | `task2c.py` | Done |
| [3](task3/) | The full lap | `task3.py` | Rebuilding: lane following with speed limits is in; the pickup halt, Speed 40 zone, parking and lane changes are next |

---

## Repository layout

```text
.
├── README.md               This file
├── requirements.txt        Python packages the code imports
├── .gitignore
├── assets/                 Demo video and a still from it
├── tests/                  Offline checks that run without CoppeliaSim
│   └── task3/
│       └── test_offline_replay.py
│
├── task1a/                 Ackermann steering geometry
├── task1b/                 Path tracking in CoppeliaSim
├── task1c/                 Lane detection on recorded camera clips
├── task2a/                 Lane following (bird's-eye-view detector + Stanley)
├── task2b/                 Traffic sign and obstacle detection
├── task2c/                 Parking with an ArUco marker
└── task3/                  The full lap
```

The task folders follow the layout of e-Yantra's theme repository, so each
task's own README and run commands work as written.

### What I wrote and what came with the theme

| Files | From | Notes |
|---|---|---|
| Scenes (`*.ttt`), evaluation tools, clips, sample images, reference images | e-Yantra | Used as provided |
| Template `.py` files in `task1a`–`task2c` | e-Yantra template, my code inside | My code is in the `ADD YOUR IMPLEMENTATION HERE` block of each file |
| `task3/task3.py` | Me | Written from scratch as one self-contained file |
| `README.md`, `task3/README.md`, `tests/`, `requirements.txt`, `.gitignore` | Me | |

---

## Setup

1. **Python 3.10** with the packages in `requirements.txt`, for example:

   ```sh
   conda create -n niti-vahan python=3.10
   conda activate niti-vahan
   pip install -r requirements.txt
   python -c "import cv2, numpy, coppeliasim_zmqremoteapi_client; print(cv2.__version__)"
   ```

   OpenCV must be 4.7 or newer for the ArUco detector used in 2C and 3.

2. **CoppeliaSim** (EDU). Run **one instance only**: a second one quietly
   takes another remote-API port, and the scripts connect to the wrong
   simulator.

## Running a task

Each task's README has the exact steps. The simulator tasks all work the
same way:

```sh
# 1. Launch CoppeliaSim and open the task's .ttt scene (File → Open scene…)
# 2. Start the script; it waits for the simulation
conda activate niti-vahan
cd task3
python task3.py
# 3. Press ▶ Play in CoppeliaSim. ⏹ Stop ends the run and the script exits.
```

## Offline tests

`tests/` holds checks that run without CoppeliaSim. A fake simulator replays
the recorded Task 1C camera clips through the real Task 3 control loop:

```sh
python tests/task3/test_offline_replay.py
```

They check the plumbing (speed limits, clean exit when the simulation stops,
no crashes on real camera frames). They don't replace a run in the
simulator.

---

## Branches

| Branch | Purpose |
|---|---|
| `main` | Finished work for every completed task |
| `task1`, `Task2`, `Task3` | One working branch per task, merged into `main` by pull request |

Commit messages follow `feat:` / `fix:` / `docs:` / `chore:`.
