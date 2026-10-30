'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 2B of Niti Vahan (NV) Theme.
*
*  Filename:         sign_obstacle_detection.py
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
# Filename:         sign_obstacle_detection.py
# Functions:        detect_signs, detect_obstacle, isolate_colour, solidity,
#                   touches_border, fill_contour, find_red_signs,
#                   grow_through_border, classify_red_sign, find_blue_signs,
#                   letter_mask, template_match, order_corners, rectified_glyph, glyph_has_hole,
#                   classify_blue_sign, load_reference_glyphs
# Global variables: RED_RANGES, BLUE_RANGES, WHITE_RANGES, KERNEL_3, KERNEL_5,
#                   MIN_SIGN_AREA, MIN_FACE_AREA, MIN_FACE_WHITE, MIN_FACE_SHARE,
#                   ROUND_MIN_CIRCULARITY, TRIANGLE_MAX_CIRCULARITY,
#                   LETTER_SAT_RATIO, GLYPH_SHARE,
#                   MIN_TEMPLATE_MATCH, QUAD_SOLIDITY, BORDER_MARGIN, HUE_SPLIT, WARP_SIZE,
#                   OBSTACLE_MIN_PIECE, OBSTACLE_MAX_SATURATION, OBSTACLE_MIN_AREA,
#                   OBSTACLE_ASPECT, OBSTACLE_MIN_SOLIDITY, OBSTACLE_BRIDGE,
#                   OBSTACLE_CORE,
#                   REFERENCE_GLYPHS


####################### IMPORT MODULES #######################
import cv2
import numpy as np
##############################################################

# The only sign labels detect_signs() is allowed to return.
SIGN_LABELS = ("School", "Speed40", "Parking", "Hospital")


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################

import os


def detect_signs(image):
    '''
    Purpose:
    ---
    Detect every road sign visible in a single image, and report what each
    one is and how large it appears. An image can hold zero, one, or more
    than one sign at once.

    Red-bordered signs (Speed40, School) are found from their WHITE FACE:
    a white region completely enclosed by red. The face is then grown out
    through the red border to the sign's outer edge, and the outline's shape
    decides the label - a triangle is School, a circle / ellipse is Speed40.
    Blue signs (Parking, Hospital) are blue quadrilaterals carrying a white
    letter; the letter is read by matching the rectified sign against the
    reference crops, by its topology (a P has a hole, an H does not) and by
    the shade of blue. "area" is the pixel area of the sign's face, out to
    the outer edge of its red border or blue field (the pole is not counted).

    Input Arguments:
    ---
    `image` :   [ numpy.ndarray ]
        A single BGR image, of shape (height, width, 3).

    Returns:
    ---
    `detections` :  [ list of dict ]
        Zero, one, or many entries - one per sign found in the image:
        [
            {
                "label" : str,   one of SIGN_LABELS
                "area"  : int,   that sign's area in pixels
            },
            ...
        ]

    Example call:
    ---
    detections = detect_signs(image)
    '''

    detections = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = isolate_colour(hsv, RED_RANGES)
    white = isolate_colour(hsv, WHITE_RANGES)

    for mask in find_red_signs(red, white):
        label = classify_red_sign(mask)
        if label is not None:
            detections.append({"label": label, "area": int(cv2.countNonZero(mask))})

    for mask, glyph in find_blue_signs(hsv):
        label = classify_blue_sign(hsv, mask, glyph)
        detections.append({"label": label, "area": int(cv2.countNonZero(mask))})

    return detections


def detect_obstacle(image):
    '''
    Purpose:
    ---
    Detect whether the obstacle is visible in a single image, and how large
    it appears.

    The obstacle is a solid red block. It is told apart from the other red
    things in view by structure, not hue (they all share hue 0): red signs
    enclose a white face and are removed first; the overlay's corner dots and
    painted markings are pure, fully saturated red, whereas the block is a
    duller red; and a red cross or arch is far from convex. Pieces of the
    block split by a thin overlay line are bridged before it is measured.

    Input Arguments:
    ---
    `image` :   [ numpy.ndarray ]
        A single BGR image, of shape (height, width, 3).

    Returns:
    ---
    `result` :  [ dict ]
        {
            "present" : bool,   True if the obstacle is visible
            "area"    : int,    its area in pixels, 0 if not present
        }

    Example call:
    ---
    result = detect_obstacle(image)
    '''

    present = False
    area = 0

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = isolate_colour(hsv, RED_RANGES)
    white = isolate_colour(hsv, WHITE_RANGES)

    # 1. Take every red sign out of the picture, so a block touching or
    #    overlapping a red sign is not mistaken for part of it (or vice versa).
    signs = np.zeros_like(red)
    for mask in find_red_signs(red, white):
        signs |= cv2.dilate(mask, KERNEL_3)
    red = cv2.bitwise_and(red, cv2.bitwise_not(signs))

    # 2. Keep only the dull-red pieces - the block's paint, not pure overlay red.
    pieces = np.zeros_like(red)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < OBSTACLE_MIN_PIECE:
            continue
        piece = labels == i
        if hsv[..., 1][piece].mean() <= OBSTACLE_MAX_SATURATION:
            pieces[piece] = 255

    # 3. Thin red trim (1-3 px) touching the block would make it look
    #    ragged, so blobs are found on an opened copy, which only a solid
    #    body survives; each blob is then measured on the original pixels,
    #    re-joining pieces split by a thin overlay line.
    cores = cv2.morphologyEx(pieces, cv2.MORPH_OPEN, OBSTACLE_CORE)
    contours, _ = cv2.findContours(cores, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0
    for core in contours:
        # Look a little beyond the body - far enough to pick up a strip cut
        # off by a thin overlay line, which the bridge then re-joins.
        near = cv2.dilate(fill_contour(red.shape, core), OBSTACLE_BRIDGE, iterations=2)
        joined = cv2.morphologyEx(cv2.bitwise_and(pieces, near), cv2.MORPH_CLOSE, OBSTACLE_BRIDGE)
        parts, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not parts:
            continue
        contour = max(parts, key=cv2.contourArea)
        blob = fill_contour(red.shape, contour)
        blob_area = cv2.countNonZero(blob)
        if blob_area < OBSTACLE_MIN_AREA:
            continue
        _, _, w, h = cv2.boundingRect(contour)
        if not OBSTACLE_ASPECT[0] <= w / h <= OBSTACLE_ASPECT[1]:
            continue                                # a stripe or trim, not a box
        if cv2.countNonZero(cv2.bitwise_and(blob, pieces)) < 0.7 * blob_area:
            continue                                # mostly bridged gap, not paint
        # A bite taken out by a sign in front is occlusion, not a ragged
        # outline: count it as part of the body when judging solidity.
        hull = fill_contour(red.shape, cv2.convexHull(contour))
        body = blob | cv2.bitwise_and(signs, hull)
        if cv2.countNonZero(body) < OBSTACLE_MIN_SOLIDITY * cv2.countNonZero(hull):
            continue
        best = max(best, blob_area)

    if best > 0:
        present = True
        area = int(best)

    return {"present": present, "area": area}


# ------------------------------------------------------------------
# Add any helper functions and global variables you need below this
# comment, and keep them ABOVE the "END OF YOUR IMPLEMENTATION" line.
# They must be called from detect_signs() or detect_obstacle() - the
# evaluation script only ever calls those two functions. List them in
# the file header too.
# ------------------------------------------------------------------

# HSV ranges (OpenCV: H 0-180, S and V 0-255). Red wraps round hue 0.
RED_RANGES   = (((0, 80, 60), (10, 255, 255)), ((165, 80, 60), (180, 255, 255)))
BLUE_RANGES  = (((95, 100, 60), (130, 255, 255)),)
WHITE_RANGES = (((0, 0, 120), (180, 90, 255)),)

KERNEL_3 = np.ones((3, 3), np.uint8)
KERNEL_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Signs
MIN_SIGN_AREA      = 150     # px, smaller blobs are too small to read reliably
MIN_FACE_AREA      = 60      # px, white face of a red sign
MIN_FACE_WHITE     = 0.40    # share of the face that must be white (rest: symbol)
MIN_FACE_SHARE     = 0.30    # face / whole sign, red ring signs measure ~0.66
ROUND_MIN_CIRCULARITY    = 0.84   # hull circularity: Speed40 0.96-0.98
TRIANGLE_MAX_CIRCULARITY = 0.80   # hull circularity: School 0.71-0.75
LETTER_SAT_RATIO   = 0.55    # a letter pixel is this much less saturated than the field
GLYPH_SHARE        = (0.12, 0.60)   # letter (and frame) share of a blue sign
MIN_TEMPLATE_MATCH = 0.40    # cosine match: real signs 0.57-0.95, glass/lettering <= 0.26
QUAD_SOLIDITY      = 0.82
BORDER_MARGIN      = 2       # px, a sign cut off by the image edge is ignored
HUE_SPLIT          = 109.5   # Parking blue ~102-106, Hospital blue ~113
WARP_SIZE          = 64      # px, rectified blue sign used for matching

# Obstacle
OBSTACLE_MIN_PIECE      = 30
OBSTACLE_MAX_SATURATION = 225   # block ~190-205; overlay dots / cross >= 236
OBSTACLE_MIN_AREA       = 250   # px; the farthest public block is ~1500
OBSTACLE_ASPECT         = (0.4, 2.5)    # width / height of a box, not a stripe
OBSTACLE_MIN_SOLIDITY   = 0.80  # block ~0.95, red cross ~0.79, arches far lower
OBSTACLE_BRIDGE         = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 9))
OBSTACLE_CORE           = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def isolate_colour(hsv, ranges):
    '''Binary mask of the pixels of `hsv` inside any of the HSV `ranges`.'''
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    return mask


def solidity(contour):
    '''Contour area over its convex hull's area (1.0 for a convex shape).'''
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return cv2.contourArea(contour) / hull_area if hull_area > 0 else 0.0


def touches_border(mask):
    '''True if any pixel of `mask` lies within BORDER_MARGIN of the image edge.'''
    m = BORDER_MARGIN
    return bool(mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any())


def fill_contour(shape, contour):
    '''A filled mask of one contour.'''
    mask = np.zeros(shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask


def find_red_signs(red, white):
    '''
    Masks of every red-bordered sign: a mostly white region fully enclosed by
    red, grown outwards through the red border until the border ends.

    Growing from the face rather than taking the whole red blob keeps a red
    obstacle that touches the sign from being swallowed into it: the growth
    stops as soon as most of the new outer layer is no longer red, which
    happens everywhere else round the ring.
    '''
    signs = []
    # A small, far sign's border can be only a pixel or two thick, and JPEG
    # compression breaks it; a second pass with a stronger closing re-seals
    # it. Anything both passes find is kept once.
    for kernel in (KERNEL_3, KERNEL_5):
        closed = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)
        contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] < 0:          # outer boundary, not a hole
                continue
            face_area = cv2.contourArea(contour)
            if face_area < MIN_FACE_AREA:
                continue
            face = cv2.bitwise_and(fill_contour(red.shape, contour), cv2.bitwise_not(closed))
            face_px = cv2.countNonZero(face)
            if face_px == 0 or cv2.countNonZero(cv2.bitwise_and(face, white)) < MIN_FACE_WHITE * face_px:
                continue

            sign = grow_through_border(face, closed, face_area)
            sign_contours, _ = cv2.findContours(sign, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not sign_contours:
                continue
            sign = fill_contour(red.shape, max(sign_contours, key=cv2.contourArea))
            sign_px = cv2.countNonZero(sign)
            if sign_px < MIN_SIGN_AREA or face_px < MIN_FACE_SHARE * sign_px or touches_border(sign):
                continue
            if any(cv2.countNonZero(cv2.bitwise_and(sign, other)) > 0.3 * sign_px for other in signs):
                continue                        # already found by the first pass
            signs.append(sign)
    return signs


def grow_through_border(face, red, face_area):
    '''Dilate `face` one pixel at a time through red, until the red border ends.'''
    region = face.copy()
    # A ring's thickness is a fraction of the face radius; cap the growth so
    # it can never run away along a large red neighbour.
    max_steps = int(0.6 * np.sqrt(face_area / np.pi)) + 3
    for _ in range(max_steps):
        layer = cv2.bitwise_and(cv2.dilate(region, KERNEL_3), cv2.bitwise_not(region))
        layer_px = cv2.countNonZero(layer)
        red_layer = cv2.bitwise_and(layer, red)
        if layer_px == 0 or cv2.countNonZero(red_layer) < 0.5 * layer_px:
            break
        region |= red_layer
    return region


def classify_red_sign(mask):
    '''"School" for a triangle, "Speed40" for a circle or ellipse, else None.

    Judged on the convex hull, so a sign partly hidden behind the obstacle
    keeps its shape: the hull bridges the bite. A round sign's hull is close
    to a circle (circularity 0.96-0.98, seen even obliquely or occluded) and
    has many short edges; a triangular sign's is ~0.72 with 3-5 straight edges.
    '''
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    perimeter = cv2.arcLength(hull, True)
    if perimeter <= 0:
        return None
    circularity = 4 * np.pi * cv2.contourArea(hull) / (perimeter * perimeter)
    edges = len(cv2.approxPolyDP(hull, 0.03 * perimeter, True))

    if circularity >= ROUND_MIN_CIRCULARITY and edges >= 6:
        return "Speed40"
    if circularity <= TRIANGLE_MAX_CIRCULARITY and edges <= 5:
        return "School"
    return None                                 # neither shape - do not guess


def find_blue_signs(hsv):
    '''(mask, glyph) for every blue quadrilateral carrying a P or H letter.

    `glyph` is the sign's letter (see letter_mask), rectified to a WARP_SIZE
    square. Blue glass, panels and dark lettering on buildings are rejected:
    they carry no letter, or one that matches neither reference crop.
    '''
    blue = isolate_colour(hsv, BLUE_RANGES)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, KERNEL_3)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    signs = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_SIGN_AREA or solidity(contour) < QUAD_SOLIDITY:
            continue
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        if not 4 <= len(quad) <= 6:
            continue
        sign = fill_contour(blue.shape, contour)
        if touches_border(sign):
            continue

        sign_px = cv2.countNonZero(sign)
        letter = letter_mask(hsv, blue, sign)
        if not GLYPH_SHARE[0] <= cv2.countNonZero(letter) / sign_px <= GLYPH_SHARE[1]:
            continue                            # plain glass, panel or lettering

        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(contour))
        glyph = rectified_glyph(letter, order_corners(np.float32(quad).reshape(4, 2)))
        if REFERENCE_GLYPHS and max(template_match(glyph, ref) for ref in
                                    REFERENCE_GLYPHS.values()) < MIN_TEMPLATE_MATCH:
            continue                            # looks like neither a P nor an H sign
        signs.append((sign, glyph))
    return signs


def letter_mask(hsv, blue, sign):
    '''Pixels inside `sign` far less saturated than, and as bright as, its blue.

    Judged against the sign's own field rather than fixed levels, so a grey
    letter in a dim render counts just as a white one in a bright render.
    '''
    field = cv2.bitwise_and(blue, sign) > 0
    if not field.any():
        return np.zeros_like(sign)
    field_sat = np.median(hsv[..., 1][field])
    field_val = np.median(hsv[..., 2][field])
    light = (hsv[..., 1] <= LETTER_SAT_RATIO * field_sat) & (hsv[..., 2] >= field_val)
    return np.where(light & (sign > 0), 255, 0).astype(np.uint8)


def template_match(glyph, ref):
    '''Cosine similarity of two letter masks: 1 identical, 0 for a blank sign.'''
    norm = np.sqrt(glyph.sum() * ref.sum())
    return float((glyph * ref).sum() / norm) if norm > 0 else 0.0


def order_corners(pts):
    '''Corners sorted top-left, top-right, bottom-right, bottom-left.'''
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def rectified_glyph(letter, quad):
    '''The sign's letter mask, warped from `quad` to a WARP_SIZE square.'''
    n = WARP_SIZE - 1
    target = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    warp = cv2.getPerspectiveTransform(quad, target)
    glyph = cv2.warpPerspective(letter, warp, (WARP_SIZE, WARP_SIZE), flags=cv2.INTER_NEAREST)
    return (glyph > 0).astype(np.float32)


def glyph_has_hole(glyph):
    '''True if the central letter encloses a hole, as a P does and an H does not.'''
    m = int(0.15 * WARP_SIZE)                   # skip the Parking sign's white frame
    centre = (glyph[m:-m, m:-m] * 255).astype(np.uint8)
    contours, hierarchy = cv2.findContours(centre, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    min_hole = 0.01 * centre.size
    return any(hierarchy[0][i][3] >= 0 and cv2.contourArea(c) >= min_hole
               for i, c in enumerate(contours))


def classify_blue_sign(hsv, mask, glyph):
    '''"Parking" or "Hospital", by majority of three independent cues.'''
    votes = 0                                   # > 0 means Parking

    # Cue 1 - match against the reference crops, when they are available.
    if REFERENCE_GLYPHS:
        score = {label: template_match(glyph, ref) for label, ref in REFERENCE_GLYPHS.items()}
        votes += 1 if score["Parking"] > score["Hospital"] else -1

    # Cue 2 - topology of the letter.
    votes += 1 if glyph_has_hole(glyph) else -1

    # Cue 3 - shade: Parking is a lighter, greener blue than Hospital.
    blue_px = cv2.bitwise_and(isolate_colour(hsv, BLUE_RANGES), mask) > 0
    votes += 1 if np.median(hsv[..., 0][blue_px]) < HUE_SPLIT else -1

    return "Parking" if votes > 0 else "Hospital"


def load_reference_glyphs():
    '''Rectified white letters of the reference crops, keyed by label.

    reference_images/ is resolved next to this file, as the grader places it.
    If it is missing the classifier still works on its other two cues.
    '''
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_images")
    glyphs = {}
    for label, name in (("Parking", "P.jpg"), ("Hospital", "Hospital.png")):
        ref = cv2.imread(os.path.join(folder, name))
        if ref is None:
            return {}
        hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        blue = isolate_colour(hsv, BLUE_RANGES)
        contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {}
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(contour))
        glyphs[label] = rectified_glyph(letter_mask(hsv, blue, fill_contour(blue.shape, contour)),
                                        order_corners(np.float32(quad).reshape(4, 2)))
    return glyphs


REFERENCE_GLYPHS = load_reference_glyphs()


##############################################################
################ END OF YOUR IMPLEMENTATION ##################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################

def validate_signs(detections, image_name):
    '''
    Purpose:
    ---
    Check that detect_signs() returned the expected structure and normalise
    it, so a malformed return is reported here instead of silently scoring
    zero during evaluation.

    Input Arguments:
    ---
    `detections` :  [ object ]     whatever detect_signs() returned
    `image_name` :  [ str ]        name of the image, used in error messages

    Returns:
    ---
    `clean` :       [ list of dict ]   [{"label": str, "area": int}, ...]
    '''
    where = "detect_signs() on {}".format(image_name)

    if not isinstance(detections, list):
        raise TypeError("{} must return a list, got {}".format(where, type(detections).__name__))

    clean = []
    for index, entry in enumerate(detections):
        entry_where = "{}, entry {}".format(where, index)

        if not isinstance(entry, dict):
            raise TypeError("{} must be a dict, got {}".format(entry_where, type(entry).__name__))

        missing = {"label", "area"} - set(entry.keys())
        if missing:
            raise ValueError("{} is missing the key(s): {}".format(entry_where, ", ".join(sorted(missing))))

        label = entry["label"]
        if label not in SIGN_LABELS:
            raise ValueError("{} returned label = '{}', expected one of {}".format(
                entry_where, label, ", ".join(SIGN_LABELS)))

        area = _validate_area(entry["area"], entry_where)
        clean.append({"label": label, "area": area})

    return clean


def validate_obstacle(result, image_name):
    '''
    Purpose:
    ---
    Check that detect_obstacle() returned the expected structure and
    normalise it.

    Input Arguments:
    ---
    `result` :      [ object ]     whatever detect_obstacle() returned
    `image_name` :  [ str ]        name of the image, used in error messages

    Returns:
    ---
    `clean` :       [ dict ]       {"present": bool, "area": int}
    '''
    where = "detect_obstacle() on {}".format(image_name)

    if not isinstance(result, dict):
        raise TypeError("{} must return a dict, got {}".format(where, type(result).__name__))

    missing = {"present", "area"} - set(result.keys())
    if missing:
        raise ValueError("{} is missing the key(s): {}".format(where, ", ".join(sorted(missing))))

    present = result["present"]
    if not isinstance(present, (bool, np.bool_)):
        raise TypeError("{} returned present of type {}, expected a bool".format(
            where, type(present).__name__))
    present = bool(present)

    area = _validate_area(result["area"], where)
    if not present and area != 0:
        raise ValueError("{} returned present=False but area={}, expected 0".format(where, area))

    return {"present": present, "area": area}


def _validate_area(area, where):
    if isinstance(area, bool) or not isinstance(area, (int, float, np.integer, np.floating)):
        raise TypeError("{} returned area of type {}, expected a number".format(
            where, type(area).__name__))
    area = int(round(float(area)))
    if area < 0:
        raise ValueError("{} returned a negative area: {}".format(where, area))
    return area
