import cv2
import numpy as np

RUNNING_THRESHOLD = 5.0   # pixels/frame
LOITER_THRESHOLD = 1.5    # pixels/frame
ERRATIC_THRESHOLD = 5     # direction reversals in last 30 positions

SHELF_ZONE = None  # (x, y, w, h)


def set_shelf_zone(frame):
    global SHELF_ZONE
    print("Draw shelf zone with mouse, then press ENTER/SPACE to confirm (C/ESC to skip).")
    roi = cv2.selectROI("Select Shelf Zone", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Select Shelf Zone")
    SHELF_ZONE = roi if (roi != (0, 0, 0, 0) and roi[2] > 0 and roi[3] > 0) else None
    return SHELF_ZONE


def init_tracker(frame, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi_gray = gray[y1:y2, x1:x2]
    if roi_gray.size == 0:
        return None
    pts = cv2.goodFeaturesToTrack(
        roi_gray, maxCorners=20, qualityLevel=0.3, minDistance=7, blockSize=7
    )
    if pts is not None:
        pts[:, 0, 0] += x1
        pts[:, 0, 1] += y1
    return pts


def update(prev_gray, curr_gray, points):
    if points is None or len(points) == 0:
        return None, None
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, points, None)
    if next_pts is None or status is None:
        return None, None
    mask = status.ravel() == 1
    good_prev = points[mask]
    good_next = next_pts[mask]
    if len(good_next) == 0:
        return None, None
    return good_prev, good_next


def compute_speed(prev_points, curr_points):
    if prev_points is None or curr_points is None or len(prev_points) == 0:
        return 0.0
    diffs = curr_points.reshape(-1, 2) - prev_points.reshape(-1, 2)
    return float(np.mean(np.linalg.norm(diffs, axis=1)))


def _count_direction_changes(positions):
    if len(positions) < 3:
        return 0
    pts = np.array(positions, dtype=float)
    changes = 0
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - pts[i - 1]
        v2 = pts[i + 1] - pts[i]
        if np.dot(v1, v2) < 0:
            changes += 1
    return changes


def compute_behavior_score(speed_history, position_history):
    score = 0.0
    hist = list(speed_history)
    if len(hist) < 30:
        return score

    avg_speed = sum(hist[-30:]) / 30

    if avg_speed > RUNNING_THRESHOLD:
        score += 0.3

    if avg_speed < LOITER_THRESHOLD and len(position_history) > 60:
        if SHELF_ZONE is not None:
            cx, cy = list(position_history)[-1]
            zx, zy, zw, zh = SHELF_ZONE
            if zx <= cx <= zx + zw and zy <= cy <= zy + zh:
                score += 0.4
        else:
            score += 0.4

    direction_changes = _count_direction_changes(list(position_history)[-30:])
    if direction_changes > ERRATIC_THRESHOLD:
        score += 0.3

    return min(score, 1.0)
