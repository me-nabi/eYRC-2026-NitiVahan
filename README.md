# Niti Vahan — eYRC 2026-27 · Team 4328

Solutions for the **Niti Vahan** theme of the e-Yantra Robotics Competition
2026-27. Niti Vahan is a camera-driven Ackermann vehicle in CoppeliaSim:
it follows lanes, reads traffic signs, avoids obstacles and parks itself
using an ArUco marker.

Every task lives in its own folder, exactly where e-Yantra's releases put it.
Each folder has its own README with the task's files and how to run it.

---

## Demo

[![A full Task 3 lap in the Hard arena (click to play)](assets/task3-hard-lap-poster.jpg)](assets/task3-hard-lap.mp4)

**A full Task 3 lap in `Task_3_Hard.ttt`** (1 min 27 s, no sound). Click the
image to play it. The window at the top left is the vehicle's own camera,
with its live sign, obstacle and ArUco detections and the simulation time,
speed and steering angle. The vehicle halts at the Hospital pickup point,
slows down in the Speed 40 zone, changes lane round the obstacles, and
finishes parked in the bay.

---

## Repository layout

```text
.
├── README.md               You are here: overview, setup, workflow
├── requirements.txt        Python packages the code imports
├── .gitignore
│
├── assets/                 Media for this README (demo video and its poster)
│
├── tests/                  Offline checks, run on a laptop without CoppeliaSim
│   └── task3/
│       └── test_offline_replay.py
│
├── task1a/                 Ackermann steering geometry
├── task1b/                 Path tracking in CoppeliaSim
├── task1c/                 Lane detection on recorded camera clips
├── task2a/                 Lane following in the arena (BEV detector + Stanley)
├── task2b/                 Traffic sign and obstacle detection on still images
├── task2c/                 Parking in a bay with an ArUco marker
└── task3/                  Full lap: pickup halt, speed zone, lane change, parking
```

### Why the task folders sit at the top level

They mirror e-Yantra's own repository. Official updates are merged in from
upstream, and every instruction sheet runs commands such as
`cd ~/eYRC_26-27_Niti-Vahan/task3`. Moving or renaming these folders would
break both. Team-only material goes in `tests/` instead.

### What is ours and what is e-Yantra's

| Kind of file | Owner | Rule |
|---|---|---|
| Scenes (`*.ttt`), evaluation tools, clips, public images, reference images | e-Yantra | Never edited |
| Boilerplate `.py` files in `task1a`–`task2c` | e-Yantra, with our code inside | We write only inside the `ADD YOUR IMPLEMENTATION HERE` block |
| `task3/task3.py` | Team 4328 | Written from scratch, one self-contained file |
| `README.md`, `assets/`, `tests/`, `requirements.txt`, `.gitignore`, `task3/README.md` | Team 4328 | Never submitted |

---

## Task overview

| Task | Topic | Our code | Needs CoppeliaSim |
|---|---|---|---|
| [1A](task1a/) | Ackermann wheel angles from one steering angle | `ackermann_steering.py` | No |
| [1B](task1b/) | Following a recorded path | `path_tracking.py` | Yes |
| [1C](task1c/) | Lane detection on video clips | `lane_detection.py` | No |
| [2A](task2a/) | Lane following: bird's-eye-view detector + Stanley control | `task2a.py` | Yes |
| [2B](task2b/) | Sign and obstacle detection in still images | `sign_obstacle_detection.py` | No |
| [2C](task2c/) | Parking from ArUco pose | `task2c.py` | Yes |
| [3](task3/) | The full lap, built from 2A + 2B + 2C | `task3.py` | Yes |

---

## Setup

1. **Python environment** — the conda environment from Task 0:

   ```sh
   conda activate NV_4328
   pip install -r requirements.txt      # only if something is missing
   python -c "import cv2, numpy, coppeliasim_zmqremoteapi_client; print(cv2.__version__)"
   ```

   OpenCV must be 4.7 or newer for the ArUco detector used in 2C and 3.

2. **CoppeliaSim** — the version e-Yantra specifies. Run **one instance
   only**: a second one silently takes another remote-API port and scripts
   connect to the wrong simulator.

## Running a task

Each task's README has the exact steps. The pattern for the simulator tasks
is the same:

```sh
# 1. Launch CoppeliaSim and open the task's .ttt scene (File → Open scene…)
# 2. Run the script; it waits for the simulation
conda activate NV_4328
cd task3
python task3.py
# 3. Press ▶ Play in CoppeliaSim. ⏹ Stop ends the run and the script exits.
```

## Offline tests

`tests/` holds checks that run without CoppeliaSim, using a fake simulator
fed with the recorded Task 1C camera clips:

```sh
python tests/task3/test_offline_replay.py
```

They check the plumbing (speed limits, exit on stop, no crashes on real
camera frames). They do **not** replace a run in the simulator.

---

## Git workflow

| Branch | Purpose |
|---|---|
| `main` | Finished, reviewed work for every completed task |
| `task1`, `Task2`, `Task3` | One working branch per task, merged into `main` by pull request |

- e-Yantra's releases (new scenes, tools, boilerplates) arrive by merging
  `upstream/main` into the task branch.
- A task branch can show e-Yantra's empty boilerplates for earlier tasks if it
  was cut from `main` before those tasks were merged. That is harmless: a
  merge back into `main` only carries what the branch changed. Merge `main`
  into the task branch to see the finished earlier tasks there too.
- Commit messages follow `feat:` / `fix:` / `docs:` / `chore:`.

## Submission hygiene

- Submit only what each task's instructions ask for. For Task 3 that is
  `task3.py` alone.
- `task3/reference_images/` is a practice copy of the 2B reference crops. It
  is git-ignored and must not go into the zip.
- Before zipping: no `cv2.imshow()`, plots or `input()`, and no testing
  switches left on (see `task3/README.md`).
