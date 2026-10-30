'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 2A of Niti Vahan (NV) Theme.
*
*  Filename:         task2a.py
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
# Filename:         task2a.py
# Functions:        detect_lane, compute_control, ackermann_wheel_angles,
#                   _ground_to_pixel, _build_bev_matrix, _find_runs,
#                   _scan_markings, _closest, _vote_lane_side,
#                   _centre_points, _anchor_on_divider, _fit_centre,
#                   _lane_name, _no_lane
# Global variables: STATE (LaneState), BEV_MATRIX, BAND_ROWS, BAND_X,
#                   ROAD_KERNEL_WHITE, ROAD_KERNEL_YELLOW, plus the tuning
#                   constants at the top of the implementation block


####################### IMPORT MODULES #######################
import sys
import time

import cv2
import numpy as np

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
##############################################################


##################### SCENE CONSTANTS ########################
# Paths into the CoppeliaSim scene hierarchy, read off Task_2A.ttt.
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'
STEER_LEFT    = '/steeringLeft'
STEER_RIGHT   = '/steeringRight'
MOTOR_LEFT    = '/motorLeft'
MOTOR_RIGHT   = '/motorRight'

# The integer signal the evaluation raises when the vehicle must stop.
STOP_SIGNAL = 'NV_stop'
##############################################################


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################

# ---------------------------------------------------------------------------
# Camera geometry, read off Task_2A.ttt. These give an exact bird's-eye view
# (inverse perspective map) of the road with a CONSTANT metres-per-pixel scale,
# so every error below is in metres and the Task 1B style gains carry over.
# ---------------------------------------------------------------------------
IMG_W, IMG_H = 640, 480
CAM_FOV      = 1.6581                  # rad, horizontal perspective angle
CAM_HEIGHT   = 0.126                   # m, lens above the road surface (z = 0.05)
CAM_PITCH    = np.radians(30.0)        # camera tilted 30 deg down

# Bird's-eye view window, in metres measured from the point on the road
# directly below the camera. X is forward, Y is to the RIGHT.
BEV_PPM   = 500                        # bird's-eye pixels per metre
BEV_X_MIN = 0.09                       # nearer than this the hood is in view
BEV_X_MAX = 0.60
BEV_Y_MAX = 0.32                       # +/- lateral half-width kept
BEV_W     = int(2 * BEV_Y_MAX * BEV_PPM)
BEV_H     = int((BEV_X_MAX - BEV_X_MIN) * BEV_PPM)

# Road and vehicle
LANE_WIDTH    = 0.20                   # m, edge-line centre to divider centre
FRONT_AXLE_X  = 0.0125                 # m, front axle ahead of the camera
NEAR_X_MAX    = 0.25                   # m, samples used for cte / heading
LOCAL_SMOOTH  = 0.3                    # EMA weight on the previous near fit
WHEEL_RADIUS  = 0.0225                 # m
WHEELBASE     = 0.120                  # Task 1A constants
TRACK_WIDTH   = 0.110
WHEEL_OFFSET  = 0.0275
MAX_STEER     = np.radians(35.0)       # keeps the inner wheel under 45 deg

# Detection tuning
N_BANDS       = 25                     # horizontal strips scanned in the BEV
GATE          = 0.06                   # m, how far a marking may sit from prediction
MAX_LINE_W    = 0.045                  # m, wider white blobs are not the divider
MIN_POINTS    = 3                      # centre points needed for a usable fit
MAX_JUMP      = 0.10                   # m, a jump this big means a wrong line was used
INIT_FRAMES   = 5                      # frames of voting before the lane is fixed
REACQUIRE_AFTER = 5                    # lost frames before the old fit is dropped

# Control tuning (Stanley)
K_STANLEY     = 2.0                    # cross-track gain
K_HEADING     = 0.7                    # heading-error gain
K_SOFT        = 0.10                   # m/s, keeps Stanley sane at low speed
STEER_SMOOTH  = 0.3                    # 0 = no filtering, 1 = frozen
CRUISE        = 4.5                    # rad/s on straights
CORNER_SPEED  = 2.5                    # rad/s on the tightest bends
BEND_FULL     = 2.5                    # 1/m, curvature that calls for CORNER_SPEED
LOST_SPEED    = 2.0                    # rad/s while the lane is not seen
LOST_HOLD     = 4                      # frames the last steering is held


def _ground_to_pixel(x, y):
    '''Project a road point (x forward, y right, metres) into the camera.'''
    f  = (IMG_W / 2.0) / np.tan(CAM_FOV / 2.0)
    zc = x * np.cos(CAM_PITCH) + CAM_HEIGHT * np.sin(CAM_PITCH)
    yc = -x * np.sin(CAM_PITCH) + CAM_HEIGHT * np.cos(CAM_PITCH)
    return IMG_W / 2.0 + f * y / zc, IMG_H / 2.0 + f * yc / zc


def _build_bev_matrix():
    '''Homography that maps the camera image onto the metric bird's-eye view.'''
    ground = [(BEV_X_MIN, -0.10), (BEV_X_MIN, 0.10),
              (BEV_X_MAX, -0.30), (BEV_X_MAX, 0.30)]
    src = [_ground_to_pixel(x, y) for x, y in ground]
    dst = [((y + BEV_Y_MAX) * BEV_PPM, (BEV_X_MAX - x) * BEV_PPM)
           for x, y in ground]
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))


BEV_MATRIX = _build_bev_matrix()
ROAD_KERNEL_WHITE  = np.ones((11, 11), np.uint8)
ROAD_KERNEL_YELLOW = np.ones((21, 21), np.uint8)
BAND_ROWS  = np.linspace(0, BEV_H, N_BANDS + 1).astype(int)
# Forward distance (m) at the centre of every band, nearest band last
BAND_X     = BEV_X_MAX - (BAND_ROWS[:-1] + BAND_ROWS[1:]) / 2.0 / BEV_PPM


class LaneState:
    '''Everything the detector and controller remember between frames.'''
    def __init__(self):
        self.lane_side  = 0            # -1 = left lane, +1 = right lane, 0 = unknown
        self.side_votes = []
        self.fit        = None         # centre-line polynomial y(x), metres
        self.local      = None         # near-field fit used for the errors
        self.lane_width = LANE_WIDTH   # refined online where both lines are seen
        self.lost       = 0            # consecutive frames without a fit
        self.rejects    = 0            # consecutive fits rejected as jumps
        self.steer      = 0.0          # last commanded steering angle


STATE = LaneState()


def _find_runs(profile, min_count):
    '''Contiguous column runs in a band profile -> list of (centre_m, width_m).'''
    on = profile >= min_count
    if not on.any():
        return []
    edges = np.diff(np.concatenate(([0], on.view(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    runs = []
    for s, e in zip(starts, ends):
        cols = np.arange(s, e)
        w = profile[s:e].astype(float)
        centre = (cols * w).sum() / w.sum()
        runs.append((centre / BEV_PPM - BEV_Y_MAX, (e - s) / BEV_PPM))
    return runs


def _scan_markings(bev):
    '''Per band, the lateral positions of white (divider) and yellow (edge) marks.'''
    hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 90, 90), (40, 255, 255))
    white  = cv2.inRange(hsv, (0, 0, 180), (180, 50, 255))

    # Real markings are painted ON the asphalt, so keep only marks that touch
    # dark road. This throws away white buildings, the white hood and anything
    # else beside the road that happens to share a colour with the paint.
    road = cv2.inRange(hsv, (0, 0, 5), (180, 60, 70))
    white  &= cv2.dilate(road, ROAD_KERNEL_WHITE)
    yellow &= cv2.dilate(road, ROAD_KERNEL_YELLOW)

    white_runs, yellow_runs = [], []
    for i in range(N_BANDS):
        r0, r1 = BAND_ROWS[i], BAND_ROWS[i + 1]
        wp = np.count_nonzero(white[r0:r1], axis=0)
        yp = np.count_nonzero(yellow[r0:r1], axis=0)
        # A narrow white run is a dash; wide ones are stop bars, crossings, etc.
        white_runs.append([c for c, w in _find_runs(wp, 2) if w <= MAX_LINE_W])
        yellow_runs.append([c for c, w in _find_runs(yp, 2) if w <= 2 * MAX_LINE_W])
    return white_runs, yellow_runs


def _closest(runs, target, gate):
    '''The run nearest to `target`, or None if none is within `gate`.'''
    if not runs:
        return None
    best = min(runs, key=lambda c: abs(c - target))
    return best if abs(best - target) <= gate else None


def _vote_lane_side(white_runs, yellow_runs):
    '''Which lane the car starts in, from where the divider passes the car.

    The dashes are fitted with a straight line and read at the car itself
    (x = 0), so a car that starts angled towards the divider is not fooled
    by dashes further ahead that already appear across its axis.
    Divider to the right of the car -> left lane (-1), and vice versa.
    Without dashes, the nearest yellow edge decides: on the left -> left lane.
    '''
    pts = [(BAND_X[i], y) for i in range(N_BANDS) for y in white_runs[i]]
    if len(pts) >= 3:
        x, y = np.array(pts).T
        at_car = np.polyfit(x, y, 1)[1] if np.ptp(x) > 0.08 else np.median(y)
        return -1 if at_car > 0 else 1
    near = range(N_BANDS // 2, N_BANDS)
    edges = [min(yellow_runs[i], key=abs) for i in near if yellow_runs[i]]
    if edges:
        return -1 if np.median(edges) < 0 else 1
    return 0


def _centre_points(white_runs, yellow_runs, side, fit, half):
    '''Lane-centre samples (x, y) built from the three painted lines.

    For the right lane (side = +1) the centre lies half a lane to the right of
    the divider, half a lane to the left of our own (right) edge, and one and
    a half lanes to the right of the far (left) edge; mirrored for side = -1.
    Each mark is moved PERPENDICULAR to the lane, not along the BEV row, so
    the samples stay on the centre line through tight bends. The prediction
    used to pick marks is the previous centre fit, or "straight ahead".
    '''
    xs, ys, both_widths = [], [], []
    gate = GATE if fit is not None else 2 * GATE
    for i in range(N_BANDS):
        x = BAND_X[i]
        pc, slope = 0.0, 0.0
        if fit is not None:
            pc, slope = np.polyval(fit, x), 2 * fit[0] * x + fit[1]
        # On a lane running at an angle a BEV row cuts the lines obliquely,
        # so their sideways spacing grows by 1/cos(angle).
        stretch = np.sqrt(1.0 + slope * slope)
        nx, ny = -slope / stretch, 1.0 / stretch     # unit normal, to the right
        h = half * stretch

        div  = _closest(white_runs[i],  pc - side * h, gate)
        edge = _closest(yellow_runs[i], pc + side * h, gate)
        far  = _closest(yellow_runs[i], pc - 3 * side * h, gate)

        if div is not None and edge is not None:
            both_widths.append(abs(edge - div) / stretch)
        # (lateral position of the mark, signed offset to the centre)
        for y, d in ((div, side * half), (edge, -side * half),
                     (far, 3 * side * half)):
            if y is not None:
                xs.append(x + d * nx)
                ys.append(y + d * ny)
    return np.array(xs), np.array(ys), both_widths


def _anchor_on_divider(white_runs, side, half):
    '''A rough straight centre line placed off the nearest divider dashes.'''
    near = range(N_BANDS // 3, N_BANDS)
    dashes = [min(white_runs[i], key=abs) for i in near if white_runs[i]]
    if len(dashes) < 2:
        return None
    return np.array([0.0, 0.0, np.median(dashes) + side * half])


def _fit_centre(xs, ys):
    '''Robust quadratic (or straight) fit y(x) of the lane centre.'''
    deg = 2 if len(xs) >= 5 and np.ptp(xs) > 0.10 else 1
    w = 1.0 / (0.15 + xs)                      # trust near samples more
    fit = np.polyfit(xs, ys, deg, w=w)
    resid = np.abs(np.polyval(fit, xs) - ys)
    keep = resid < 0.03                         # drop one-off mismatches
    if keep.sum() >= MIN_POINTS and keep.sum() < len(xs):
        fit = np.polyfit(xs[keep], ys[keep], deg, w=w[keep])
    if deg == 1:
        fit = np.concatenate(([0.0], fit))
    return fit


def _lane_name(st):
    return {-1: "left", 1: "right"}.get(st.lane_side, "unknown")


def _no_lane(st):
    '''The detection handed over when this frame shows no usable lane.'''
    return {"ok": False, "lane": _lane_name(st),
            "cte": 0.0, "heading": 0.0, "bend_ahead": 0.0}


def detect_lane(frame):
    '''
    Purpose:
    ---
    Work out, from a single camera frame, how wrong the vehicle currently is -
    and hand back whatever `compute_control()` needs in order to correct it.

    This is your Task 1C detector, extended. Task 1C answered *where the lane
    centre is* and *which lane the vehicle is in*; a controller cannot use
    either of those directly. It needs to know how far the vehicle is from
    where it should be, and which way it is pointing.

    Input Arguments:
    ---
    `frame` :   [ numpy.ndarray ]
        One BGR frame from the vehicle's camera, of shape (height, width, 3),
        the right way up and in the right colour order.

    Returns:
    ---
    `detection` :   [ dict ]
        {
            "ok"         : bool,   False when no lane could be found
            "lane"       : str,    "left", "right" or "unknown"
            "cte"        : float,  m, lane centre relative to the front axle,
                                   positive when the centre is to the RIGHT
            "heading"    : float,  rad, lane direction relative to the car,
                                   positive when the lane runs to the RIGHT
            "bend_ahead" : float,  1/m, sharpest curvature anywhere in view
        }

    Example call:
    ---
    detection = detect_lane(frame)
    '''

    st = STATE
    bev = cv2.warpPerspective(frame, BEV_MATRIX, (BEV_W, BEV_H),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 255, 0))   # never "road"
    white_runs, yellow_runs = _scan_markings(bev)

    # 1. Decide, once, which lane we were placed in. After that the side is
    #    held, so a lost frame or a drift over the divider never flips it -
    #    the car is always steered back into the lane it started in.
    if len(st.side_votes) < INIT_FRAMES:
        vote = _vote_lane_side(white_runs, yellow_runs)
        if vote != 0:
            st.side_votes.append(vote)
        st.lane_side = 1 if sum(st.side_votes) > 0 else -1 if st.side_votes else 0
    if st.lane_side == 0:
        return _no_lane(st)

    # 2. Turn divider and edge marks into lane-centre samples and fit them.
    half = st.lane_width / 2.0
    fit = st.fit if st.lost < REACQUIRE_AFTER else None
    if fit is None:
        # Re-acquiring: anchor on the dashed divider, wherever it is, and put
        # the centre on OUR side of it. This pulls the car back into its own
        # lane even if it has wandered over the divider while lost.
        fit = _anchor_on_divider(white_runs, st.lane_side, half)
    xs, ys, widths = _centre_points(white_runs, yellow_runs,
                                    st.lane_side, fit, half)

    if len(xs) < MIN_POINTS:
        st.lost += 1
        if st.lost >= REACQUIRE_AFTER:
            st.fit = None
        return _no_lane(st)

    new_fit = _fit_centre(xs, ys)
    if fit is not None and abs(np.polyval(new_fit, 0.2) - np.polyval(fit, 0.2)) > MAX_JUMP:
        # The centre cannot move this far in one frame - a wrong mark was
        # picked up. Treat it as a lost frame; if it keeps happening, the old
        # prediction is the stale one, so drop it and re-acquire from scratch.
        st.lost += 1
        st.rejects += 1
        if st.rejects >= 2:
            st.fit, st.local, st.rejects = None, None, 0
        return _no_lane(st)
    # Light temporal smoothing: kills single-frame jitter without lagging.
    st.fit = new_fit if fit is None else 0.5 * new_fit + 0.5 * fit
    st.lost = 0
    st.rejects = 0
    if len(widths) >= 3:
        measured = float(np.clip(np.median(widths), 0.16, 0.25))
        st.lane_width = 0.9 * st.lane_width + 0.1 * measured

    # 3. Error signals at the front axle (Stanley's reference point).
    #    They come from the NEAR samples only: the corners are tighter (radius
    #    0.3 - 0.5 m) than the full view is deep, and a parabola stretched
    #    over a quarter turn reports a badly tilted heading. Far samples are
    #    still used above, to track the lines from frame to frame.
    near = xs <= NEAR_X_MAX
    if near.sum() >= MIN_POINTS + 1:
        local = _fit_centre(xs[near], ys[near])
    else:
        local = st.fit
    st.local = local if st.local is None else \
        LOCAL_SMOOTH * st.local + (1.0 - LOCAL_SMOOTH) * local
    a, b, c = st.local
    x0 = FRONT_AXLE_X
    return {
        "ok": True,
        "lane": _lane_name(st),
        "cte": float(a * x0 * x0 + b * x0 + c),
        "heading": float(np.arctan(2 * a * x0 + b)),
        # How hard the road bends anywhere in view - lets the car slow down
        # BEFORE a corner instead of once it is already in it.
        "bend_ahead": float(max(abs(2 * a), abs(2 * st.fit[0]))),
    }


def ackermann_wheel_angles(delta):
    '''Task 1A: split one steering angle into the two front-wheel angles.'''
    if delta == 0.0:
        return 0.0, 0.0
    R = WHEELBASE / np.tan(delta)
    half = (TRACK_WIDTH / 2.0) - WHEEL_OFFSET
    return float(np.arctan(WHEELBASE / (R - half))), \
           float(np.arctan(WHEELBASE / (R + half)))


def compute_control(detection, stop_requested):
    '''
    Purpose:
    ---
    Turn the errors from detect_lane() into the three numbers the vehicle is
    driven with, and obey the stop flag.

    Stanley law on the camera's cross-track and heading errors (in metres
    and radians, thanks to the metric bird's-eye view). The single steering
    angle is then split by the Task 1A Ackermann geometry. Speed drops ahead
    of bends, and goes to zero whenever the stop flag is up.

    Input Arguments:
    ---
    `detection` :   [ dict ]
        Whatever detect_lane() returned for this frame.

    `stop_requested` :  [ bool ]
        True while the evaluation is holding the vehicle at a stop point.

    Returns:
    ---
    `left_angle`, `right_angle` :   [ float ]
        The two front-wheel steering angles, in radians, positive to the left.

    `speed` :   [ float ]
        Target velocity for both drive motors, in rad/s.

    Example call:
    ---
    left_angle, right_angle, speed = compute_control(detection, stop_requested)
    '''

    st = STATE

    if detection is not None and detection["ok"]:
        # Slow down for bends (including the one coming up) and when far off
        # the centre line.
        bend = min(1.0, detection["bend_ahead"] / BEND_FULL)
        speed = CRUISE - (CRUISE - CORNER_SPEED) * bend
        speed *= max(0.6, 1.0 - 3.0 * abs(detection["cte"]))

        v = speed * WHEEL_RADIUS
        # Positive steering turns LEFT; the errors are positive to the RIGHT.
        delta = -(K_HEADING * detection["heading"]
                  + np.arctan2(K_STANLEY * detection["cte"], v + K_SOFT))
        delta = float(np.clip(delta, -MAX_STEER, MAX_STEER))
        st.steer = STEER_SMOOTH * st.steer + (1.0 - STEER_SMOOTH) * delta
    else:
        # Lane not seen: hold the last steering angle and creep, so a single
        # bad frame costs nothing. If the loss drags on, ease the wheels back
        # to straight and keep crawling until the lines come back into view -
        # stopping for good would never finish the lap.
        speed = LOST_SPEED
        if st.lost > LOST_HOLD:
            st.steer *= 0.8

    left, right = ackermann_wheel_angles(st.steer)

    if stop_requested:
        return left, right, 0.0            # hold still, keep the loop alive
    return left, right, float(speed)


##############################################################
############## END OF YOUR IMPLEMENTATION ####################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################
#
# Connecting to the simulator, reading the camera and writing to the joints.
# None of it involves a decision you are being marked on - it is here so that
# every team reads the same picture and drives the same vehicle.
#
#####################################################################

def connect_and_locate():
    '''Open the remote API connection and look up every scene handle once.

    Each getObject() is a network round trip, which is why they all happen
    here rather than inside the loop.
    '''
    try:
        sim = RemoteAPIClient().getObject('sim')
        sim.getSimulationTime()
    except Exception as err:
        raise ConnectionError(
            f'Could not reach CoppeliaSim on the ZMQ Remote API port.\n'
            f'  Is CoppeliaSim running with Task_2A.ttt open?\n'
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
                f'  Open Task_2A.ttt from the repository.\n'
                f'  Simulator said: {err}')
    return sim, handles


def read_frame(sim, handles):
    '''Grab one frame from the vehicle's camera as a BGR image.

    The vision sensor hands back a raw byte buffer and a resolution, not an
    image, and three corrections are needed to turn one into the other. None
    of these problems announces itself - each produces a detector that looks
    like it is working on a frame that is wrong:

      * handleVisionSensor() - this scene's sensor renders only when asked.
        Without it every read returns the SAME frame for the whole lap.
      * cv2.flip(frame, 0) - the buffer's first row is the BOTTOM of the
        image, so the road comes out vertically mirrored.
      * RGB2BGR - the buffer is RGB and OpenCV assumes BGR. Without the swap
        every HSV threshold you tuned in Task 1C selects the wrong colour.

    Note `res[1], res[0]` in the reshape too: the resolution comes back as
    (width, height) while NumPy wants rows first.

    Returns None if no frame is ready yet, which happens on the first few
    iterations after the simulation starts.
    '''
    sim.handleVisionSensor(handles['vision_sensor'])
    img, res = sim.getVisionSensorImg(handles['vision_sensor'], 0)
    if len(img) == 0:
        return None
    frame = np.frombuffer(img, dtype=np.uint8).reshape((res[1], res[0], 3))
    frame = cv2.flip(frame, 0)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def drive(sim, handles, left_angle, right_angle, speed):
    '''Write the two steering angles and the drive speed to the joints.'''
    sim.setJointTargetPosition(handles['steer_left'], float(left_angle))
    sim.setJointTargetPosition(handles['steer_right'], float(right_angle))
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))


def main():
    sim, handles = connect_and_locate()

    # While you are developing you press Play yourself. Under evaluation the
    # harness resets the scene, places the vehicle in the lane being tested
    # and starts the simulation - so wait for that rather than starting your
    # own, which would race the harness into position.
    #
    # Your script must never call startSimulation(), stopSimulation() or move
    # the vehicle. Reading the camera and driving the joints is all it does.
    deadline = time.monotonic() + 120.0
    while sim.getSimulationState() != sim.simulation_advancing_running:
        if time.monotonic() > deadline:
            print('The simulation never started. Press Play in CoppeliaSim, '
                  'then run this script again.')
            return 1
        time.sleep(0.05)
    print('Simulation running - driving.')

    frames = 0
    try:
        # The harness stops the simulation when the lap is over, which is the
        # cue to exit - hence testing the state rather than looping forever.
        while sim.getSimulationState() == sim.simulation_advancing_running:
            frame = read_frame(sim, handles)
            if frame is None:
                continue
            frames += 1

            # getInt32Signal() returns None until the signal is first set, so
            # "not set" reads as "not stopping" and the first frames behave.
            stop_requested = bool(sim.getInt32Signal(STOP_SIGNAL))

            detection = detect_lane(frame)
            left_angle, right_angle, speed = compute_control(detection,
                                                             stop_requested)
            drive(sim, handles, left_angle, right_angle, speed)
    except KeyboardInterrupt:
        print('\nInterrupted.')
    except Exception as err:
        # A call raising because the simulation stopped mid-frame is normal at
        # the end of a run; anything else is a bug worth seeing.
        print(f'Loop ended: {type(err).__name__}: {err}')
    finally:
        # Without this, whatever speed was last commanded is still being
        # applied and the vehicle drives on unsteered.
        try:
            sim.setJointTargetVelocity(handles['motor_left'], 0.0)
            sim.setJointTargetVelocity(handles['motor_right'], 0.0)
        except Exception:
            pass

    print(f'{frames} frames processed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
