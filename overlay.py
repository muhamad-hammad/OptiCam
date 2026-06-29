import cv2
import risk_engine as re_engine

_HUD_COLOR = (0, 255, 255)
_BAG_COLOR = (255, 165, 0)
_SHELF_COLOR = (128, 0, 128)
_TRAIL_COLOR = (255, 0, 255)


def draw_person(frame, pid, state):
    x1, y1, x2, y2 = [int(v) for v in state["bbox"]]
    name = state["name"]
    rscore = state["risk_score"]

    _, color = re_engine.risk_level(rscore)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    tag = f"Staff: {name}" if name != "Unknown" else "Unknown"
    cv2.putText(
        frame,
        f"[{pid}] {tag}  R:{rscore:.2f}",
        (x1, max(y1 - 6, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
    )


def draw_risk_bar(frame, state):
    x1, _, x2, y2 = [int(v) for v in state["bbox"]]
    rscore = state["risk_score"]
    _, color = re_engine.risk_level(rscore)

    bar_w = x2 - x1
    filled = int(bar_w * rscore)
    cv2.rectangle(frame, (x1, y2 + 2), (x1 + bar_w, y2 + 7), (50, 50, 50), -1)
    cv2.rectangle(frame, (x1, y2 + 2), (x1 + filled, y2 + 7), color, -1)


def draw_motion_trail(frame, state):
    # every other point for dotted appearance
    trail = list(state["trail"])
    for j in range(1, len(trail)):
        if j % 2 == 0:
            cv2.circle(frame, trail[j], 2, _TRAIL_COLOR, -1)


def draw_alert_marker(frame, state):
    x1, _, _, y2 = [int(v) for v in state["bbox"]]
    cv2.putText(
        frame,
        "! ALERT",
        (x1, y2 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 220),
        2,
    )


def draw_bag(frame, detection):
    x1, y1, x2, y2 = [int(v) for v in detection["bbox"]]
    cv2.rectangle(frame, (x1, y1), (x2, y2), _BAG_COLOR, 2)
    cv2.putText(
        frame,
        f"{detection['label']} {detection['conf']:.2f}",
        (x1, max(y1 - 6, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _BAG_COLOR,
        2,
    )


def draw_shelf_zone(frame, shelf_zone):
    if shelf_zone is None:
        return
    zx, zy, zw, zh = shelf_zone
    cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), _SHELF_COLOR, 1)
    cv2.putText(
        frame,
        "SHELF",
        (zx, zy - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _SHELF_COLOR,
        1,
    )


def draw_hud(frame, stats):
    lines = [
        f"FPS: {stats['fps']:.1f}",
        f"Persons: {stats['persons']}",
        f"Alerts: {stats['alerts']}",
        f"Staff: {stats['staff']}  Unknown: {stats['unknown']}",
        f"In: {stats['entries']}  Out: {stats['exits']}",
    ]
    for li, txt in enumerate(lines):
        cv2.putText(
            frame,
            txt,
            (10, 25 + li * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            _HUD_COLOR,
            2,
        )
