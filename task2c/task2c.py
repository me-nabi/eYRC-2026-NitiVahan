'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 2C of Niti Vahan (NV) Theme.
*
*  Filename:         task2c.py
*  Created:          2026
*  Last Modified:
*  Author:           e-Yantra Team
*
*  You are ONLY allowed to write your code inside the block marked
*  "ADD YOUR IMPLEMENTATION HERE". Do not change anything outside it - the
*  evaluation script relies on the rest of this file staying as it is.
*
*****************************************************************************************
'''

# Team ID:          4328
# Author List:      Nabi
# Filename:         task2c.py
# Functions:        parking_manoeuvre, reset_state, travel_per_frame,
#                   turn_radius, turn_out_offset,
#                   plan_cross_heading, final_steering, filter_lateral
# Global variables: STATE (memory between frames), plus the tuning and
#                   calibration constants at the top of the implementation block


####################### IMPORT MODULES #######################
import argparse
import sys
import time

import cv2
import numpy as np

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
##############################################################


##################### SCENE CONSTANTS ########################
# Paths into the CoppeliaSim scene hierarchy, read off Task_2C.ttt.
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'
STEER_LEFT    = '/steeringLeft'
STEER_RIGHT   = '/steeringRight'
MOTOR_LEFT    = '/motorLeft'
MOTOR_RIGHT   = '/motorRight'

# Two parking bays sit side by side to the RIGHT of the road, long axis along
# it. Each carries an ArUco marker at its head, facing back down the road:
# id 0 on bay 0 (nearer the road), id 1 on bay 1 (further right). The vehicle
# is spawned on the road, parallel to the bays, short of them and to their left.
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# Which bay to park in: 0 or 1. This is the default - `python task2c.py --bay 1`
# overrides it for one run without editing the file.
TARGET_ID = 1

# Bay geometry, for your parking logic. Distances are measured along the road
# from the vehicle's centre to the line the markers stand on.
BAY_MOUTH_FORWARD  = 0.37    # m - the vehicle's centre is at the bay mouth here
BAY_MIDDLE_FORWARD = 0.19    # m - ...and in the middle of the bay here
BAY_WIDTH          = 0.22    # m - the vehicle is 0.18 m across
##############################################################


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################

# =========================================================================
#  The manoeuvre is a planned S-curve in three phases:
#
#   1. CROSS  - turn in and hold a crossing heading, chosen at the start as
#               the gentlest angle that gets across in the road available;
#   2. OUT    - turn back straight at a fixed steering angle, started when
#               the offset left equals what that turn-out will cover;
#   3. FINAL  - line up on the centre line, straighten, creep in, stop in the
#               middle of the bay.
#
#  Why planned rather than pure feedback: the provided pose estimator is
#  accurate while the vehicle drives steadily and once it is close to the
#  marker, but during and just after hard steering its heading runs a few
#  degrees ahead of the truth, and the lateral offset - rebuilt from that
#  heading - is then out by tens of millimetres. Steering on those readings
#  straightens the vehicle early and makes it weave. So each turn is sized
#  from the vehicle's measured turning radius and flown without waiting on
#  the lateral reading, which is only acted on where it can be trusted.
# =========================================================================

# ---- vehicle and camera ----
STEER_SLIP       = 0.86             # measured: turns 86% as tightly as tan(d)/L says
FRONT_AXLE_AHEAD = 0.06             # m, front axle ahead of the vehicle centre

# ---- phase 1: cross over ----
MIN_HEADING      = np.deg2rad(20.0)
# Steepest crossing heading; bay 1 needs about this much to get across.
MAX_HEADING      = np.deg2rad(42.0)
# The marker must stay readable: as the vehicle closes in at a steep heading
# the marker moves off-centre, and seen that obliquely the ArUco detector
# stops finding it at ~39 deg in Task_2C.ttt - well inside the 95 deg view.
# Past BEARING_SAFE the crossing heading is eased off, BEARING_GUARD_GAIN
# degrees per degree of excess.
BEARING_SAFE     = np.deg2rad(32.0)
BEARING_GUARD_GAIN = 2.0
TURN_IN_STEERING = np.deg2rad(35.0)
HEADING_GAIN     = 1.6              # steering per radian of heading error
# The estimator predicts heading from the steering commanded, so the steering
# must not jump: a wheel still swinging towards a new angle turns the vehicle
# less than predicted. Limit how far the steering moves per frame.
STEER_RATE       = np.deg2rad(5.0)
# In the final phase the vehicle is close to the marker and the estimate is
# sharp, so the steering may move faster - enough to catch an overshoot left
# by the turn-out straight away.
FINAL_STEER_RATE = np.deg2rad(10.0)
TURN_OUT_DONE_AT = 0.40             # m of `forward`: aim to be across by here

# ---- phase 2: turn out ----
TURN_OUT_STEERING = np.deg2rad(30.0)
# While the steering winds on (and later off) at STEER_RATE the vehicle keeps
# moving: allow for that ramp, in metres of travel, when planning the route.
RAMP_TRAVEL      = 0.016
OUT_ENDS_AT      = np.deg2rad(4.0)  # heading at which the unwinding finishes the job
# Sideways travel of the front axle over a turn-out, measured in Task_2C.ttt
# over fifteen runs into both bays: about -8 mm from ~23 deg and -9 mm from
# ~37 deg (negative = it ends up slightly short of where it started).
OUT_SHIFT_AT_ZERO = -0.0064         # m
OUT_SHIFT_PER_RAD = -0.0041         # m per radian of heading

# ---- phase 3: final approach ----
MAX_STEERING     = np.deg2rad(40.0)
NEAR_LINE_SLOPE  = 0.08             # m of offset per radian of heading
CLOSE_GAIN       = 2.5              # heading gain once close in, where the
CLOSE_FROM       = 0.30             # m of `forward` - estimate is sharp
FINAL_CURVATURE  = 3.5              # 1/m: with offset e left, hold at most
                                    # acos(1 - k e) ~ sqrt(2 k e) of heading
# In the last few centimetres the vehicle can hardly move sideways any more,
# and a degree of leftover heading costs more width at the lines than a
# millimetre of offset. So the heading allowed tapers to zero by TAPER_TO:
# from there on, the only job is to be straight.
TAPER_FROM       = 0.45             # m of `forward`
TAPER_TO         = 0.27             # m of `forward`
CENTRE_SHIFT_MAX = 0.008            # m, cap on aiming the centre (final_steering)

# ---- speeds ----
# Deliberately gentle. The estimator integrates heading over the distance
# moved per frame and trusts at most 1 cm of it, and far from the marker its
# range only updates in ~3 cm jumps. At 0.8 rad/s the vehicle covers 18 mm/s:
# under 1 cm per frame even on a slow machine (~0.45 s per frame), and a park
# still takes well under the 120 s limit.
CRUISE_SPEED     = 0.8              # rad/s
CREEP_SPEED      = 0.5              # rad/s for the last stretch into the bay
CREEP_FROM       = BAY_MOUTH_FORWARD + 0.02   # m
STOP_LEAD        = 0.002            # m, the vehicle rolls about this far once cut
STILL_FRAMES     = 4                # frames held at zero speed before "parked"

# ---- calibration of the provided pose ----
# `forward` comes from a range the estimator smooths (each frame moves it
# 40% of the way to the new reading), so while driving it lags by about 1.5
# frames' travel; and a stop command only takes effect a frame later. How far
# a frame is depends on the machine's loop speed, so the travel per frame is
# measured as the vehicle goes, and the stop is called that much early.
# Standing still, `forward` reads ~1 mm long and `lateral` 3-4 mm to the
# right (measured in Task_2C.ttt for both bays); those are taken off as is.
FORWARD_BIAS     = 0.001            # m
LATERAL_BIAS     = -0.0035          # m
SMOOTHING_LAG    = 1.5              # frames of travel `forward` trails by
COMMAND_DELAY    = 1.0              # frames before a stop takes effect

# ---- lateral filter ----
# Predicted from the last value and the motion since, then nudged towards
# each reading: weakly far out, firmly close in where the reading is good,
# and not at all during the turn-out, when the reading is at its worst.
LATERAL_TRUST_FAR  = 0.25
LATERAL_TRUST_NEAR = 0.6

# ---- marker lost ----
# One missing frame is normal; if it lasts, creep while turning gently back
# towards the side the marker was last seen on.
LOST_HOLD        = 2                # frames to carry on with the last command
SEARCH_STEERING  = np.deg2rad(20.0)
SEARCH_SPEED     = 0.4              # rad/s

# ---- state kept between frames ----
STATE = {}


def reset_state():
    '''Start a run from scratch: nothing seen, wheels straight, standing still.'''
    STATE.clear()
    STATE.update({"phase": "plan", "side": 0.0, "cross_heading": MAX_HEADING,
                  "steering": 0.0, "speed": 0.0, "lost": 0, "stopping": 0,
                  "last_bearing": 0.0, "lateral": None, "forward": None,
                  "heading": 0.0, "raw_forward": None, "step": None})


reset_state()


def parking_manoeuvre(pose):
    '''
    Purpose:
    ---
    Decide, every frame, how to steer and how fast to drive so that the
    vehicle ends up inside the target bay - on its centre line, parallel to
    it, stopped in the middle.

    A planned S-curve (see the notes above): cross over at a heading chosen
    from the geometry, turn out at a fixed steering angle at the moment the
    offset left matches that turn-out, then line up, straighten, creep in and
    stop in the middle. `parked` is reported once the vehicle has been held
    still there for a few frames.

    Input Arguments:
    ---
    `pose` :    [ dict or None ]
        None on a frame where the target bay's marker was not seen, else
        'lateral' (m, + = vehicle left of the centre line), 'heading' (rad,
        + = turned left), 'forward' (m to the marker line) and 'bearing'
        (rad, + = marker to the left).

    Returns:
    ---
    `steering` :    [ float ]   radians, positive to the left
    `speed` :       [ float ]   rad/s, positive forwards
    `parked` :      [ bool ]    True once the vehicle is stopped in the bay

    Example call:
    ---
    steering, speed, parked = parking_manoeuvre(pose)
    '''

    st = STATE

    if pose is None:
        st["lost"] += 1
        st["lateral"] = None                # re-seed the filter on return
        st["raw_forward"] = None
        if st["stopping"]:
            return 0.0, 0.0, False
        if st["lost"] > LOST_HOLD:
            st["steering"] = float(np.copysign(SEARCH_STEERING, st["last_bearing"]))
            st["speed"] = SEARCH_SPEED
        return st["steering"], st["speed"], False

    st["lost"] = 0
    st["last_bearing"] = pose["bearing"]
    heading = pose["heading"]
    step = travel_per_frame(pose["forward"])
    forward = pose["forward"] - FORWARD_BIAS - SMOOTHING_LAG * step
    lateral = filter_lateral(pose, trust=0.0 if st["phase"] == "out" else None) - LATERAL_BIAS

    # In the middle of the bay: stop, hold still for a few frames, then report.
    if st["stopping"] or forward - COMMAND_DELAY * step <= BAY_MIDDLE_FORWARD + STOP_LEAD:
        st["stopping"] += 1
        st["steering"], st["speed"] = 0.0, 0.0
        return 0.0, 0.0, st["stopping"] > STILL_FRAMES

    if st["phase"] == "plan":
        st["side"] = 1.0 if lateral > 0 else -1.0      # + : the bay is to the right
        st["cross_heading"] = plan_cross_heading(abs(lateral), forward)
        st["phase"] = "cross"

    side = st["side"]
    if st["phase"] == "cross":
        # Hold the crossing heading; turn out once the offset left is what
        # a turn-out from the present heading will cover (or if overshot).
        excess = max(0.0, abs(pose["bearing"]) - BEARING_SAFE)
        hold = st["cross_heading"] - BEARING_GUARD_GAIN * excess
        target = HEADING_GAIN * (-side * hold - heading)
        target = float(np.clip(target, -TURN_IN_STEERING, TURN_IN_STEERING))
        if side * lateral <= turn_out_offset(abs(heading)):
            st["phase"] = "out"
    if st["phase"] == "out":
        target = side * TURN_OUT_STEERING
        if -side * heading <= OUT_ENDS_AT:
            st["phase"] = "final"
    if st["phase"] == "final":
        target = final_steering(lateral, heading, forward)

    rate = FINAL_STEER_RATE if st["phase"] == "final" else STEER_RATE
    st["steering"] = float(np.clip(target, st["steering"] - rate, st["steering"] + rate))
    st["speed"] = CREEP_SPEED if forward < CREEP_FROM else CRUISE_SPEED
    return st["steering"], st["speed"], False


def travel_per_frame(forward):
    '''How far the vehicle moves along the bay per frame, smoothed, m.'''
    st = STATE
    last, st["raw_forward"] = st["raw_forward"], forward
    if last is not None and st["speed"] > 0.0:
        moved = float(np.clip(last - forward, 0.0, 0.015))
        st["step"] = moved if st["step"] is None else 0.7 * st["step"] + 0.3 * moved
    return st["step"] or 0.0


def turn_radius(steering):
    '''Radius the vehicle actually turns on at a steady steering angle, m.'''
    return WHEELBASE / (np.tan(steering) * STEER_SLIP)


def turn_out_offset(heading):
    '''How far the FRONT AXLE moves sideways turning out from `heading`, m.

    Only the rear axle moves along the heading - it runs round an arc and
    crosses by radius * (1 - cos h) - while the front axle, which `lateral`
    measures, sits a wheelbase ahead and swings back by WHEELBASE * sin h as
    the vehicle straightens. The two nearly cancel, so the front axle hardly
    moves sideways at all during a turn-out. The small remainder, measured
    over runs into both bays (23 to 37 deg), fits a straight line.
    '''
    return OUT_SHIFT_AT_ZERO + OUT_SHIFT_PER_RAD * heading


def plan_cross_heading(offset, forward):
    '''Gentlest crossing heading that gets across `offset` in the road left.

    Road needed = turn in + straight crossing + turn out (each turn also
    allowing for the steering ramp); it must fit before TURN_OUT_DONE_AT.
    Too far to fit even at MAX_HEADING: cross at MAX_HEADING regardless -
    the final approach mops up what is left.
    '''
    r_in = turn_radius(TURN_IN_STEERING)
    r_out = turn_radius(TURN_OUT_STEERING)
    available = forward - TURN_OUT_DONE_AT
    for deg in np.arange(np.rad2deg(MIN_HEADING), np.rad2deg(MAX_HEADING) + 0.5, 1.0):
        h = np.deg2rad(deg)
        side_in = r_in * (1.0 - np.cos(h))
        side_out = r_out * (1.0 - np.cos(h))
        crossing = max(offset - side_in - side_out, 0.0) / np.tan(h)
        needed = (r_in + r_out) * np.sin(h) + crossing + 2.0 * RAMP_TRAVEL
        if needed <= available:
            return float(h)
    return float(MAX_HEADING)


def final_steering(lateral, heading, forward):
    '''Line up on the centre line, then straighten for the stop.'''
    # `lateral` is the front axle's offset, but the park is judged by the
    # body: a front axle on the line with the nose still turned leaves the
    # centre FRONT_AXLE_AHEAD * sin(heading) off it. Aim the centre (capped).
    lateral -= float(np.clip(FRONT_AXLE_AHEAD * np.sin(heading), -CENTRE_SHIFT_MAX, CENTRE_SHIFT_MAX))
    offset = abs(lateral)
    taper = float(np.clip((forward - TAPER_TO) / (TAPER_FROM - TAPER_TO), 0.0, 1.0))
    allowed = MAX_HEADING * taper
    turn_out = np.sqrt(2.0 * FINAL_CURVATURE * offset)
    desired = -float(np.copysign(min(allowed, turn_out, offset / NEAR_LINE_SLOPE), lateral))
    gain = CLOSE_GAIN if forward < CLOSE_FROM else HEADING_GAIN
    return float(np.clip(gain * (desired - heading), -MAX_STEERING, MAX_STEERING))


def filter_lateral(pose, trust=None):
    '''Lateral offset, smoothed against what the vehicle's motion allows.'''
    st = STATE
    reading, forward = pose["lateral"], pose["forward"]
    if st["lateral"] is None:
        st["lateral"], st["forward"], st["heading"] = reading, forward, pose["heading"]
        return reading
    # The rear axle moves along the heading: d forward shifts it sideways by
    # d * tan(h) (both positive to the left). The front axle, which `lateral`
    # measures, is a wheelbase ahead and swings by WHEELBASE * d(sin h).
    heading = pose["heading"]
    advanced = st["forward"] - forward
    swing = WHEELBASE * (np.sin(heading) - np.sin(st["heading"]))
    predicted = st["lateral"] + advanced * np.tan(heading) + swing
    if trust is None:
        trust = LATERAL_TRUST_NEAR if forward < BAY_MOUTH_FORWARD + 0.1 else LATERAL_TRUST_FAR
    st["lateral"] = predicted + trust * (reading - predicted)
    st["forward"], st["heading"] = forward, heading
    return st["lateral"]


##############################################################
############## END OF YOUR IMPLEMENTATION ####################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################
#
# Connecting to the simulator, reading the camera, finding the marker, working
# out the vehicle's pose relative to the bay, and writing to the joints. None
# of it involves a decision you are marked on.
#
#####################################################################

WHEELBASE      = 0.120     # L, metres
TRACK_WIDTH    = 0.110     # W, metres
WHEEL_OFFSET   = 0.0275    # O, metres
STEER_LIMIT    = np.deg2rad(45.0)

# ---- camera and marker, as in Task_2C.ttt ----
IMG_W, IMG_H  = 640, 480
FOCAL_PX      = (IMG_W / 2) / np.tan(np.deg2rad(95.0) / 2)   # 95 deg horizontal FOV
CAMERA_MATRIX = np.array([[FOCAL_PX, 0, IMG_W / 2],
                          [0, FOCAL_PX, IMG_H / 2],
                          [0, 0, 1]])
CAM_PITCH     = np.deg2rad(30.0)     # camera tilted 30 deg down
CAM_ABOVE_MK  = 0.176 - 0.110        # camera height minus marker-centre height, m
CAM_AHEAD     = 0.047                # camera is this far ahead of the vehicle centre
# The black pattern, not the board: the 0.12 m board has a white border and
# the pattern is 80% of it.
MARKER_SIDE   = 0.096
_H = MARKER_SIDE / 2
MARKER_CORNERS_3D = np.array([[-_H, _H, 0], [_H, _H, 0],
                              [_H, -_H, 0], [-_H, -_H, 0]], np.float32)

# ---- pose filter ----
YAW_BLEND       = 0.12               # how far each marker reading pulls the heading
YAW_GATE        = np.deg2rad(15.0)   # readings further than this from the prediction are rejected
AMBIGUITY_RATIO = 1.5                # PnP's two answers must differ this much in fit to trust one


def ackermann_wheel_angles(delta):
    '''Split one steering angle into the two front-wheel angles.

    This is Task 1A's geometry, provided here so that Task 2C is only about
    the manoeuvre. The kingpins sit WHEEL_OFFSET inboard of each wheel
    centre, so the triangle is built on the kingpin-to-kingpin width.
    '''
    if abs(delta) < 1e-9:
        return 0.0, 0.0
    l = WHEELBASE
    w = TRACK_WIDTH - 2 * WHEEL_OFFSET
    s, c = np.sin(delta), np.cos(delta)
    left = np.arctan2(2 * l * s, 2 * l * c - w * s)
    right = np.arctan2(2 * l * s, 2 * l * c + w * s)
    return float(left), float(right)


def connect_and_locate():
    '''Open the remote API connection and look up every scene handle once.'''
    try:
        sim = RemoteAPIClient().getObject('sim')
        sim.getSimulationTime()
    except Exception as err:
        raise ConnectionError(
            f'Could not reach CoppeliaSim on the ZMQ Remote API port.\n'
            f'  Is CoppeliaSim running with Task_2C.ttt open?\n'
            f'  Simulator said: {err}')

    handles = {}
    for name, path in (('vision_sensor', VISION_SENSOR),
                       ('steer_left', STEER_LEFT),
                       ('steer_right', STEER_RIGHT),
                       ('motor_left', MOTOR_LEFT),
                       ('motor_right', MOTOR_RIGHT)):
        try:
            handles[name] = sim.getObject(path)
        except Exception as err:
            raise RuntimeError(
                f'No object at "{path}" in the open scene.\n'
                f'  Open Task_2C.ttt from the repository.\n'
                f'  Simulator said: {err}')
    return sim, handles


def read_frame(sim, handles):
    '''Grab one frame from the vehicle's camera as a BGR image.

    Three corrections turn the sensor's raw buffer into an image, and none of
    the three announces itself if you leave it out:

      * handleVisionSensor() - the sensor renders only when asked.
      * cv2.flip(frame, 0)   - the buffer's first row is the BOTTOM row.
      * RGB2BGR              - the buffer is RGB; OpenCV assumes BGR.
    '''
    sim.handleVisionSensor(handles['vision_sensor'])
    img, res = sim.getVisionSensorImg(handles['vision_sensor'], 0)
    if len(img) == 0:
        return None
    frame = np.frombuffer(img, dtype=np.uint8).reshape((res[1], res[0], 3))
    frame = cv2.flip(frame, 0)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def find_marker(detector, frame, target_id):
    '''The target marker's four corners in the image (top-left, top-right,
    bottom-right, bottom-left), or None when it is not in this frame.'''
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return None
    for quad, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) == int(target_id):
            return quad.reshape(4, 2)
    return None


class PoseEstimator:
    '''Where the vehicle is relative to the target bay, from the marker.

    Position comes straight from the marker each frame. Heading is harder: a
    small marker far away gives a noisy reading, and a square seen nearly
    face-on has two mirror-image poses that fit its corners almost equally
    well. So heading is predicted from the steering actually commanded, and
    each clear marker reading pulls that prediction a little toward itself.
    The vehicle is spawned parallel to the bays, which is where it starts.
    '''

    def __init__(self):
        self.heading = 0.0      # rad, + = turned RIGHT (internal convention)
        self.rho = None         # smoothed horizontal range to the marker, m

    @staticmethod
    def _bearing(corners):
        '''Horizontal bearing to the marker centre, rad, + = to the RIGHT.'''
        cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
        xc = (cx - IMG_W / 2) / FOCAL_PX
        yc = (IMG_H / 2 - cy) / FOCAL_PX
        return float(np.arctan2(xc, np.cos(CAM_PITCH) + yc * np.sin(CAM_PITCH)))

    @staticmethod
    def _pnp(corners):
        '''Heading (rad, + = RIGHT, or None if ambiguous) and horizontal range (m).'''
        _, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            MARKER_CORNERS_3D, corners.astype(np.float32), CAMERA_MATRIX,
            np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols = []
        for rv, tv, e in zip(rvecs, tvecs, np.array(errs).flatten()):
            R, _ = cv2.Rodrigues(rv)
            fwd = R.T @ np.array([0.0, 0.0, 1.0])   # camera forward, in the marker frame
            sols.append((float(e), float(np.arctan2(fwd[0], -fwd[2])), tv.flatten()))
        sols.sort(key=lambda s: s[0])
        t = sols[0][2]
        rho = float(np.sqrt(max(t @ t - CAM_ABOVE_MK ** 2, 1e-6)))
        clear = len(sols) < 2 or sols[1][0] > AMBIGUITY_RATIO * max(sols[0][0], 1e-6)
        return (sols[0][1] if clear else None), rho

    def update(self, corners, last_steering):
        '''The pose handed to parking_manoeuvre(), or None if no marker.'''
        if corners is None:
            return None
        bearing = self._bearing(corners)
        yaw_seen, rho_now = self._pnp(corners)
        if self.rho is None:
            self.rho = rho_now
        rho_prev, self.rho = self.rho, 0.6 * self.rho + 0.4 * rho_now
        # Distance covered since the last frame: range shrinks at cos(bearing)
        # per metre travelled.
        ds = min(max((rho_prev - self.rho) / max(np.cos(bearing), 0.3), 0.0), 0.01)
        # Steering LEFT (+) turns the heading LEFT, NEGATIVE in this convention.
        self.heading -= np.tan(last_steering) / WHEELBASE * ds
        if yaw_seen is not None and abs(yaw_seen - self.heading) < YAW_GATE:
            self.heading += YAW_BLEND * (yaw_seen - self.heading)

        los = bearing + self.heading                # line of sight, from the bay axis
        lateral_cam = -self.rho * np.sin(los)       # + = RIGHT of the centre line
        forward_cam = self.rho * np.cos(los)
        lateral_front = lateral_cam + (WHEELBASE / 2 - CAM_AHEAD) * np.sin(self.heading)
        forward = forward_cam + CAM_AHEAD * np.cos(self.heading)
        # Handed over in the Task 1 convention: POSITIVE = LEFT throughout.
        return {
            'lateral': float(-lateral_front),
            'heading': float(-self.heading),
            'forward': float(forward),
            'bearing': float(-bearing),
        }


def drive(sim, handles, steering, speed):
    '''Split the steering and write it, with the drive speed.'''
    left, right = ackermann_wheel_angles(steering)
    sim.setJointTargetPosition(handles['steer_left'], left)
    sim.setJointTargetPosition(handles['steer_right'], right)
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))


def parse_args():
    '''The bay to park in, from the command line - or TARGET_ID if not given.'''
    parser = argparse.ArgumentParser(
        description='Task 2C - park the vehicle in one of the two bays.')
    parser.add_argument('--bay', type=int, choices=(0, 1), default=None,
                        help='which bay to park in (default: TARGET_ID in this file)')
    return parser.parse_args()


def main():
    global TARGET_ID
    # Read the flag before touching the simulator, so --help and a bad
    # value are answered straight away.
    args = parse_args()
    if args.bay is not None:
        TARGET_ID = args.bay

    sim, handles = connect_and_locate()
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
        cv2.aruco.DetectorParameters())
    estimator = PoseEstimator()

    # While you are developing you press Play yourself. Under evaluation the
    # harness resets the scene, spawns the vehicle and starts the simulation,
    # so wait for that rather than starting your own.
    deadline = time.monotonic() + 120.0
    if sim.getSimulationState() != sim.simulation_advancing_running:
        print('Waiting for the simulation to start - press Play in CoppeliaSim.')
    while sim.getSimulationState() != sim.simulation_advancing_running:
        if time.monotonic() > deadline:
            print('The simulation never started. Press Play in CoppeliaSim, '
                  'then run this script again.')
            return 1
        time.sleep(0.05)
    print('Simulation running - parking in bay %d.' % TARGET_ID)

    frames, seen, parked, steering = 0, 0, False, 0.0
    try:
        while sim.getSimulationState() == sim.simulation_advancing_running:
            frame = read_frame(sim, handles)
            if frame is None:
                continue
            frames += 1

            corners = find_marker(detector, frame, TARGET_ID)
            if corners is not None:
                seen += 1
            pose = estimator.update(corners, steering)

            steering, speed, parked = parking_manoeuvre(pose)
            if parked:
                drive(sim, handles, 0.0, 0.0)
                print('Parked after %d frames.' % frames)
                break
            steering = float(np.clip(steering, -STEER_LIMIT, STEER_LIMIT))
            drive(sim, handles, steering, speed)
    except KeyboardInterrupt:
        print('\nInterrupted.')
    except Exception as err:
        print(f'Loop ended: {type(err).__name__}: {err}')
    finally:
        try:
            drive(sim, handles, 0.0, 0.0)
        except Exception:
            pass

    print(f'{frames} frames processed, marker {TARGET_ID} seen in {seen}.')
    if not parked:
        print('The run ended without parking_manoeuvre() returning parked=True.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
