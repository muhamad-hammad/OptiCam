import os
import cv2
from datetime import datetime

ALERT_DIR = "alerts"
_LOG_FILE = os.path.join(ALERT_DIR, "log.txt")

os.makedirs(ALERT_DIR, exist_ok=True)

_ALERT_COOLDOWN = 5.0
_last_alert: dict[int, float] = {}


def _bbox_overlap(b1, b2):
    ax1, ay1, ax2, ay2 = b1
    bx1, by1, bx2, by2 = b2
    return max(ax1, bx1) < min(ax2, bx2) and max(ay1, by1) < min(ay2, by2)


def compute_risk(person, bag_bboxes):
    # risk = (is_unknown × 0.4) + (behavior_score × 0.4) + (bag_interaction × 0.2)
    is_unknown = 1.0 if person["name"] == "Unknown" else 0.0
    behavior_score = float(person.get("behavior_score", 0.0))

    bag_interaction = 0.0
    if is_unknown:
        for bb in bag_bboxes:
            if _bbox_overlap(person["bbox"], bb):
                bag_interaction = 1.0
                break

    return min((is_unknown * 0.4) + (behavior_score * 0.4) + (bag_interaction * 0.2), 1.0)


def risk_level(score):
    if score < 0.3:
        return "normal", (0, 200, 0)
    if score < 0.6:
        return "watch", (0, 200, 255)
    return "alert", (0, 0, 220)


def maybe_alert(frame, pid, risk_score, reason, now):
    level, _ = risk_level(risk_score)
    if level != "alert":
        return False

    last = _last_alert.get(pid, 0.0)
    if now - last < _ALERT_COOLDOWN:
        return False

    _last_alert[pid] = now
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    img_path = os.path.join(ALERT_DIR, f"alert_{ts}_pid{pid}.jpg")
    cv2.imwrite(img_path, frame)

    with open(_LOG_FILE, "a") as f:
        f.write(f"{ts}  pid={pid}  risk={risk_score:.3f}  {reason}\n")

    return True
