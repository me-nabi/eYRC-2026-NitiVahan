# Task 3 — The Full Lap

One lap of the Task 3 arena, driven entirely from the car's camera:

1. Halt at the **Hospital** pickup point for 5 s of simulation time.
2. Keep to **1.2 rad/s** between the two Speed 40 signs, and 3.0 rad/s elsewhere.
3. **Change lane** round every obstacle in the car's own lane.
4. **Park** in the bay with the ArUco marker.

The three arenas share the road, signs and parking bay and differ only in
their obstacles: Easy has none, Medium has two, and Hard has three. Hard is
the real target.

## Files

| File | From | What it is |
|---|---|---|
| `task3.py` | Me | The whole solution, in one self-contained file |
| `Task_3_Easy.ttt` | e-Yantra | Arena, no obstacles |
| `Task_3_Medium.ttt` | e-Yantra | Arena, 2 obstacles |
| `Task_3_Hard.ttt` | e-Yantra | Arena, 3 obstacles |
| `Ubuntu_eval`, `Windows_eval.exe` | e-Yantra | The theme's evaluation tool |
| `reference_images/` | e-Yantra (local copy) | Copy of `task2b/reference_images/` for the sign classifier. Git-ignored |

## Running

```sh
conda activate niti-vahan
cd task3
python task3.py
```

Open an arena in CoppeliaSim first, then press ▶ Play. The script waits for
the simulation, drives, and exits when the simulation stops. It never starts
or stops the simulation itself, and never moves the car.

`Ubuntu_eval` is stored in git without the execute bit. Run
`chmod +x Ubuntu_eval` once before using it.

## How `task3.py` is organised

The file is laid out in sections, top to bottom:

| Section | Origin |
|---|---|
| Scene constants, speed limits, `MISSION` state | New for Task 3 |
| Bird's-eye lane detector (`detect_lane` and helpers) | Task 2A, unchanged |
| Stanley steering (`compute_control`) | Task 2A, retuned for the 3.0 / 1.2 rad/s limits |
| Speed limit (`current_speed_limit`, `apply_speed_limit`) | New for Task 3: applied to every command |
| Simulator I/O and `main()` | Task 2A's simulator code, without its external stop signal |

Sign detection (from 2B), the Hospital halt, the Speed 40 zone, lane changes
and parking (from 2C) are being added one step at a time.

## Ground rules the code follows

- **Camera only.** No positions are read from the simulator; no
  `sim.setObjectPosition()` or `sim.setObjectOrientation()` on the car.
- **No hard-coded layout.** Every action is triggered by something the camera
  sees, never by elapsed time or by counting bends.
- **Simulation time.** Every duration is measured with
  `sim.getSimulationTime()`.
- **One file.** No imports from other files in this repository.

## Checklist for a complete lap

- [ ] `TEST_ZONE_SPEED_EVERYWHERE = False` in `task3.py`
- [ ] Full lap in the Hard arena, more than once
- [ ] Speed 40 zone obeyed in all three arenas
- [ ] Drives past the School sign and the second Hospital sign
- [ ] Halt lasts 5 s of simulation time (start and end times printed)
- [ ] Script exits when the simulation stops
