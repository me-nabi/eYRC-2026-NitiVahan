'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 1C of Niti Vahan (NV) Theme.
*
*  Filename:         lane_detection.py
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
# Filename:         lane_detection.py
# Functions:        detect_lane, find_lane_markings
# Global variables: None


####################### IMPORT MODULES #######################
import argparse
import json
import os

import cv2
import numpy as np
##############################################################

# The only three values "lane" is allowed to take.
LANE_LEFT = "left"
LANE_RIGHT = "right"
LANE_UNKNOWN = "unknown"
VALID_LANES = (LANE_LEFT, LANE_RIGHT, LANE_UNKNOWN)


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################

def detect_lane(frame):
    '''
    Purpose:
    ---
    Detect the lane in a single frame and report where the centre of the lane
    is, and which of the two lanes the vehicle is currently in.

    Input Arguments:
    ---
    `frame` :   [ numpy.ndarray ]
        A single BGR frame read from the video, of shape (height, width, 3).

    Returns:
    ---
    `result` :  [ dict ]
        {
            "center_x" : int,   x-pixel of the lane centre in this frame,
                                or -1 if the lane could not be found
            "lane"     : str,   "left", "right" or "unknown"
        }
    '''

    center_x = -1
    lane = LANE_UNKNOWN

    height, width = frame.shape[:2]

    # --- Step 1: Focus on the bottom half of the frame ---
    # The road markings are most visible in the lower portion
    roi_top = height // 2
    roi = frame[roi_top:, :]

    # --- Step 2: Detect the yellow lines (road edges) ---
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yellow_lower = np.array([15, 80, 80])
    yellow_upper = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

    # --- Step 3: Detect the white dashed centre line ---
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, white_mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    # Remove yellow from white mask to avoid confusion
    white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_not(yellow_mask))

    # --- Step 4: Find x positions of markings ---
    yellow_x, white_x = find_lane_markings(yellow_mask, white_mask, width)

    # --- Step 5: Determine lane and centre ---
    # The dashed white line is the centre divider
    # If white line is to the RIGHT of frame centre -> vehicle in LEFT lane
    # If white line is to the LEFT of frame centre  -> vehicle in RIGHT lane
    frame_cx = width // 2

    if white_x is not None and yellow_x is not None:
        # We have both markers - compute lane centre between them
        # The vehicle is between the white centre line and the nearest yellow edge
        if white_x > frame_cx:
            # white line is right of centre -> LEFT lane
            # lane centre is between left yellow edge and white line
            left_yellow = min(yellow_x) if isinstance(yellow_x, list) else yellow_x
            center_x = int((left_yellow + white_x) / 2)
            lane = LANE_LEFT
        else:
            # white line is left of centre -> RIGHT lane
            right_yellow = max(yellow_x) if isinstance(yellow_x, list) else yellow_x
            center_x = int((white_x + right_yellow) / 2)
            lane = LANE_RIGHT

    elif white_x is not None:
        # Only white line found - use it to determine lane
        if white_x > frame_cx:
            lane = LANE_LEFT
            center_x = int(white_x / 2)  # roughly left of the white line
        else:
            lane = LANE_RIGHT
            center_x = int((white_x + width) / 2)  # roughly right of white line

    elif yellow_x is not None:
        # Only yellow line(s) found
        yx = yellow_x if not isinstance(yellow_x, list) else sorted(yellow_x)
        if isinstance(yx, list) and len(yx) >= 2:
            # Two yellow lines - vehicle is between them
            center_x = int((yx[0] + yx[-1]) / 2)
            lane = LANE_LEFT if center_x < frame_cx else LANE_RIGHT
        else:
            single = yx[0] if isinstance(yx, list) else yx
            if single > frame_cx:
                lane = LANE_LEFT
                center_x = int(single / 2)
            else:
                lane = LANE_RIGHT
                center_x = int((single + width) / 2)

    return {"center_x": center_x, "lane": lane}


def find_lane_markings(yellow_mask, white_mask, width):
    '''
    Purpose:
    ---
    Find the x-positions of yellow and white lane markings from binary masks.

    Input Arguments:
    ---
    `yellow_mask` : [ numpy.ndarray ]  binary mask of yellow pixels
    `white_mask`  : [ numpy.ndarray ]  binary mask of white pixels
    `width`       : [ int ]            frame width

    Returns:
    ---
    `yellow_x` : x position(s) of yellow markings, or None
    `white_x`  : x position of white centre line, or None
    '''
    yellow_x = None
    white_x = None

    # Find yellow marking columns using histogram
    yellow_hist = np.sum(yellow_mask, axis=0)
    if yellow_hist.max() > 10:
        # Find peaks: split into left and right halves
        left_half  = yellow_hist[:width // 2]
        right_half = yellow_hist[width // 2:]
        positions = []
        if left_half.max() > 10:
            positions.append(int(np.argmax(left_half)))
        if right_half.max() > 10:
            positions.append(int(np.argmax(right_half)) + width // 2)
        if len(positions) == 1:
            yellow_x = positions[0]
        elif len(positions) >= 2:
            yellow_x = positions

    # Find white centre line using histogram
    white_hist = np.sum(white_mask, axis=0)
    if white_hist.max() > 10:
        white_x = int(np.argmax(white_hist))

    return yellow_x, white_x


##############################################################
################ END OF YOUR IMPLEMENTATION ##################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################

def validate_result(result, frame_index):
    '''
    Purpose:
    ---
    Check that detect_lane() returned the expected structure and normalise it,
    so that a malformed return is reported here instead of silently scoring
    zero during evaluation.

    Input Arguments:
    ---
    `result` :          [ object ]      whatever detect_lane() returned
    `frame_index` :     [ int ]         index of the frame, used in error messages

    Returns:
    ---
    `clean` :           [ dict ]        {"center_x": int, "lane": str}
    '''
    where = "detect_lane() on frame {}".format(frame_index)

    if not isinstance(result, dict):
        raise TypeError("{} must return a dict, got {}".format(where, type(result).__name__))

    missing = {"center_x", "lane"} - set(result.keys())
    if missing:
        raise ValueError("{} is missing the key(s): {}".format(where, ", ".join(sorted(missing))))

    center_x = result["center_x"]
    if isinstance(center_x, bool) or not isinstance(center_x, (int, float, np.integer, np.floating)):
        raise TypeError("{} returned center_x of type {}, expected a number".format(
            where, type(center_x).__name__))
    center_x = int(round(float(center_x)))

    lane = result["lane"]
    if not isinstance(lane, str):
        raise TypeError("{} returned lane of type {}, expected a string".format(
            where, type(lane).__name__))
    lane = lane.strip().lower()
    if lane not in VALID_LANES:
        raise ValueError("{} returned lane = '{}', expected one of {}".format(
            where, result["lane"], ", ".join(VALID_LANES)))

    return {"center_x": center_x, "lane": lane}


def draw_overlay(frame, result):
    '''
    Purpose:
    ---
    Draw the detected lane centre and lane label on a copy of the frame.
    This is where display code belongs - never inside detect_lane().

    Input Arguments:
    ---
    `frame` :   [ numpy.ndarray ]   the frame that was passed to detect_lane()
    `result` :  [ dict ]            the validated result for that frame

    Returns:
    ---
    `canvas` :  [ numpy.ndarray ]   a copy of the frame with the overlay drawn
    '''
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    # frame centre, for reference - roughly where the vehicle is pointing
    cv2.line(canvas, (width // 2, height), (width // 2, height - 40), (128, 128, 128), 1)

    center_x = result["center_x"]
    if 0 <= center_x < width:
        cv2.line(canvas, (center_x, height), (center_x, height // 2), (0, 0, 255), 2)
        cv2.circle(canvas, (center_x, height - 10), 5, (0, 0, 255), -1)

    label = "lane: {}   center_x: {}".format(result["lane"], center_x)
    cv2.putText(canvas, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return canvas


def process_video(video_path, show=False):
    '''
    Purpose:
    ---
    Read a video frame by frame, hand each frame to detect_lane() and collect
    the results.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video file
    `show` :        [ bool ]    if True, display the overlay while processing

    Returns:
    ---
    `results` :     [ list ]    one dict per frame:
                                {"frame": int, "center_x": int, "lane": str}
    '''
    if not os.path.isfile(video_path):
        raise FileNotFoundError("no such video file: {}".format(video_path))

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise IOError("OpenCV could not open the video: {}".format(video_path))

    window = "Task 1C - {}".format(os.path.basename(video_path))
    results = []
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            # A copy is passed in, so anything drawn inside detect_lane() cannot
            # corrupt the frame used for display.
            result = validate_result(detect_lane(frame.copy()), frame_index)
            results.append({"frame": frame_index, **result})

            if show:
                cv2.imshow(window, draw_overlay(frame, result))
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            frame_index += 1
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    if not results:
        raise IOError("no frames could be read from: {}".format(video_path))

    return results


def summarise(video_path, results):
    '''
    Purpose:
    ---
    Print a one-line-per-video summary, so you can see at a glance whether the
    detector is returning anything sensible.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video that was processed
    `results` :     [ list ]    output of process_video()

    Returns:
    ---
    None
    '''
    total = len(results)
    counts = {lane: 0 for lane in VALID_LANES}
    for entry in results:
        counts[entry["lane"]] += 1
    not_found = sum(1 for entry in results if entry["center_x"] < 0)

    print("{:<28} {:>5} frames | left {:>5} | right {:>5} | unknown {:>5} | no centre {:>5}".format(
        os.path.basename(video_path), total,
        counts[LANE_LEFT], counts[LANE_RIGHT], counts[LANE_UNKNOWN], not_found))


def expand_videos(paths):
    '''
    Purpose:
    ---
    Turn the command-line arguments into a list of video files, accepting a
    FOLDER as well as individual files.

    A folder is the portable way to say "all the clips": Windows shells do not
    expand `public/*.mp4` the way bash does - cmd and PowerShell hand the
    pattern through verbatim and the script would look for a file literally
    named "*.mp4". `python lane_detection.py public` behaves the same on every
    platform.

    Input Arguments:
    ---
    `paths` :   [ list ]    the raw command-line arguments

    Returns:
    ---
    `videos` :  [ list ]    paths to individual video files, folders expanded
    '''
    videos = []
    for raw in paths:
        if os.path.isdir(raw):
            found = sorted(f for f in os.listdir(raw) if f.lower().endswith(".mp4"))
            if not found:
                raise FileNotFoundError("no .mp4 files in the folder: {}".format(raw))
            videos.extend(os.path.join(raw, f) for f in found)
        else:
            videos.append(raw)
    return videos


def main():
    parser = argparse.ArgumentParser(
        description="Task 1C - run your lane detector over one or more videos.")
    parser.add_argument("videos", nargs="+",
                        help="video file(s), or a folder holding them "
                             "(e.g. 'public')")
    parser.add_argument("--show", action="store_true",
                        help="display the detection overlay while processing (press q to stop)")
    parser.add_argument("--out", metavar="FILE",
                        help="write the per-frame results to this JSON file")
    args = parser.parse_args()

    all_results = {}
    for video_path in expand_videos(args.videos):
        results = process_video(video_path, show=args.show)
        summarise(video_path, results)
        all_results[os.path.basename(video_path)] = results

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(all_results, handle, indent=2)
        print("\nresults written to {}".format(args.out))


if __name__ == "__main__":
    main()
