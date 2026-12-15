'''
Offline test for task3/task3.py - no CoppeliaSim needed.

A fake simulator replays the recorded Task 1C camera clips through the real
main() loop of task3.py, and records every command sent to the joints.

Checks:
  A. every speed sent to the motors is within the limit in force, on every clip
  B. main() waits out a pause and exits by itself when the simulation stops
  C. the Speed 40 limit (1.2 rad/s) clamps every command once the zone is on
  D. the practice switch TEST_ZONE_SPEED_EVERYWHERE is False
  E. prints the cross-track steering gain against the Task 2A tuning

This checks plumbing, not driving: the clips do not react to the steering.

Usage (from the repository root):
    python tests/task3/test_offline_replay.py

Exit code 0 when every check passes, 1 otherwise. Dev-only; never submitted.
'''
import glob
import importlib.util
import os
import sys
import types

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True      # keep task3/ free of __pycache__

# ---- stub the ZMQ client module so task3.py imports without CoppeliaSim ----
stub = types.ModuleType('coppeliasim_zmqremoteapi_client')


class FakeSim:
    simulation_stopped = 0
    simulation_paused = 8
    simulation_advancing_running = 17

    def __init__(self, clips, pause_at=None, pause_len=0, zone_after=None):
        self.frames = []
        for path in clips:
            cap = cv2.VideoCapture(path)
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                self.frames.append(f)
        self.i = 0
        self.t = 0.0
        self.pause_at, self.pause_len, self.paused_for = pause_at, pause_len, 0
        self.zone_after = zone_after
        self.sent = []              # (frame index, speed, limit expected)
        self.steer = []
        self.calls_after_stop = 0
        self.module = None

    def getObject(self, path):
        return hash(path) & 0xffff

    def getSimulationTime(self):
        return self.t

    def getSimulationState(self):
        if self.i >= len(self.frames):
            return self.simulation_stopped
        if self.pause_at is not None and self.i == self.pause_at and self.paused_for < self.pause_len:
            self.paused_for += 1
            return self.simulation_paused
        return self.simulation_advancing_running

    def handleVisionSensor(self, h):
        pass

    def getVisionSensorImg(self, h, opt):
        # The real sensor hands back RGB, bottom row first.
        f = self.frames[self.i]
        self.i += 1
        self.t += 0.05
        if self.zone_after is not None and self.i == self.zone_after:
            self.module.MISSION["speed_zone"] = True
        raw = cv2.flip(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), 0)
        return raw.tobytes(), [raw.shape[1], raw.shape[0]]

    def setJointTargetPosition(self, h, v):
        self.steer.append(v)

    def setJointTargetVelocity(self, h, v):
        if self.i >= len(self.frames) and v == 0.0:
            self.calls_after_stop += 1
        limit = 1.2 if self.module.MISSION["speed_zone"] else 3.0
        self.sent.append((self.i, v, limit))


class FakeClient:
    sim = None

    def getObject(self, name):
        return FakeClient.sim


stub.RemoteAPIClient = FakeClient
sys.modules['coppeliasim_zmqremoteapi_client'] = stub


def load_task3():
    spec = importlib.util.spec_from_file_location('task3', REPO + '/task3/task3.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(clips, **kw):
    mod = load_task3()
    sim = FakeSim(clips, **kw)
    sim.module = mod
    FakeClient.sim = sim
    ok_count = [0]
    real_detect = mod.detect_lane

    def counting_detect(frame):
        d = real_detect(frame)
        ok_count[0] += d["ok"]
        return d
    mod.detect_lane = counting_detect
    rc = mod.main()
    return mod, sim, rc, ok_count[0]


clips = sorted(glob.glob(REPO + '/task1c/public/*.mp4'))
failures = 0

# --- Test A: every clip, full limit --------------------------------------
print('=== A: per-clip replay at the 3.0 limit ===')
worst = 0.0
for c in clips:
    mod, sim, rc, ok = run([c])
    speeds = [v for _, v, _ in sim.sent]
    over = [v for _, v, lim in sim.sent if v > lim + 1e-9]
    worst = max(worst, max(speeds))
    steer_deg = np.degrees(np.abs(sim.steer)).max()
    name = c.split('/')[-1]
    print('%s  rc=%d  lane=%-5s  ok %3d/%d  speed %.2f-%.2f  max wheel %.1f deg  over-limit %d'
          % (name, rc, mod.STATE.lane_side and mod._lane_name(mod.STATE), ok, len(sim.frames),
             min(speeds), max(speeds), steer_deg, len(over)))
    if over or rc != 0 or steer_deg > 45.0:
        failures += 1
print('highest speed sent anywhere: %.3f' % worst)

# --- Test B: pause mid-run, then stop ------------------------------------
print('\n=== B: pause for 50 polls at frame 100, then the sim stops ===')
mod, sim, rc, ok = run([clips[0]], pause_at=100, pause_len=50)
print('rc=%d  frames consumed %d/%d  pause polls %d  final motor-zero writes %d'
      % (rc, sim.i, len(sim.frames), sim.paused_for, sim.calls_after_stop))
if rc != 0 or sim.i != len(sim.frames) or sim.paused_for != 50 or sim.calls_after_stop < 2:
    failures += 1

# --- Test C: zone limit switched on mid-run ------------------------------
print('\n=== C: Speed 40 zone switched on at frame 60 ===')
mod, sim, rc, ok = run([clips[1]], zone_after=60)
before = [v for i, v, _ in sim.sent if i < 60]
after = [v for i, v, _ in sim.sent if i > 60 and v != 0.0]
over = [v for _, v, lim in sim.sent if v > lim + 1e-9]
print('before zone: max %.2f   in zone: max %.2f  min %.2f   over-limit %d'
      % (max(before), max(after), min(after), len(over)))
if over or max(after) > 1.2 + 1e-9:
    failures += 1

# --- Test D: TEST_ZONE_SPEED_EVERYWHERE ships False ----------------------
mod = load_task3()
print('\n=== D: TEST_ZONE_SPEED_EVERYWHERE = %s ===' % mod.TEST_ZONE_SPEED_EVERYWHERE)
if mod.TEST_ZONE_SPEED_EVERYWHERE:
    failures += 1

# --- Test E: steering law matches the 2A tuning in distance terms --------
print('\n=== E: cross-track steering per metre, 2A vs task3 ===')
for rads in (4.5, 3.0, 2.2, 1.2):
    v = rads * 0.0225
    old = 2.0 / (v + 0.10)
    print('  %.1f rad/s: 2A law %.1f /m   task3 law %.1f /m' % (rads, old, mod.K_CTE))

print('\nFAILURES: %d' % failures)
sys.exit(1 if failures else 0)
