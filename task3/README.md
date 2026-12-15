# Task 3 — The Full Lap

One lap of the Task 3 arena, driven entirely from the vehicle's camera:

1. Halt at the **Hospital** pickup point for 5 s of simulation time.
2. Keep to **1.2 rad/s** between the two Speed 40 signs, and 3.0 rad/s elsewhere.
3. **Change lane** round every obstacle in the vehicle's own lane.
4. **Park** in the bay with the ArUco marker.

Only the Hard arena is graded. Easy and Medium are for practice.

## Files

| File | Owner | What it is |
|---|---|---|
| `task3.py` | Team 4328 | The solution, and the **only** file submitted |
| `Task_3_Easy.ttt` | e-Yantra | Arena, no obstacles |
| `Task_3_Medium.ttt` | e-Yantra | Arena, 2 obstacles |
| `Task_3_Hard.ttt` | e-Yantra | Arena, 3 obstacles — **graded** |
| `Ubuntu_eval`, `Windows_eval.exe` | e-Yantra | Evaluation tool for the graded run |
| `reference_images/` | e-Yantra (copy) | Practice copy of `task2b/reference_images/`. Git-ignored, **never zipped** |

## Running

```sh
conda activate NV_4328
cd task3
python task3.py
```

Open the arena in CoppeliaSim first, then press ▶ Play. The script waits for
the simulation, drives, and exits when the simulation stops. It never starts
or stops the simulation itself, and never moves the vehicle.

`Ubuntu_eval` is stored in git without the execute bit. Run
`chmod +x Ubuntu_eval` once before using it.

## How `task3.py` is organised

The single file is laid out in sections, top to bottom:

| Section | Origin |
|---|---|
| Scene constants, speed limits, `MISSION` state | New for Task 3 |
| Bird's-eye lane detector (`detect_lane` and helpers) | Task 2A, unchanged |
| Stanley steering (`compute_control`) | Task 2A, retuned for the 3.0 / 1.2 rad/s limits |
| Speed limit (`current_speed_limit`, `apply_speed_limit`) | New for Task 3: applied to every command |
| Simulator I/O and `main()` | Task 2A's provided code, without `NV_stop` |

Sign detection (2B), the Hospital halt, the Speed 40 zone, lane changes and
parking (2C) are added in stages.

## Rules that shape the code

- **Camera only.** No positions are read from the simulator; no
  `sim.setObjectPosition()` or `sim.setObjectOrientation()` on the vehicle.
- **No hard-coded layout.** Every action is triggered by something the camera
  sees, never by elapsed time or by counting bends.
- **Simulation time.** Every duration is measured with
  `sim.getSimulationTime()`.
- **One file.** No imports from other files in this repository.

## Before submitting

- [ ] `TEST_ZONE_SPEED_EVERYWHERE = False` in `task3.py`
- [ ] No `cv2.imshow()`, plots or `input()`
- [ ] Full lap in the Hard arena, more than once
- [ ] Speed 40 zone obeyed in all three arenas
- [ ] Drives past the School sign and the second Hospital sign
- [ ] Halt lasts 5 s of simulation time (printed start and end times)
- [ ] Script exits when the simulation stops
- [ ] Zip contains `task3.py` only, with no `reference_images/`
