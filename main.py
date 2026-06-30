import argparse
import collections
import time

import cv2

import detector
import face_recognition as fr
import optical_flow as of
import overlay
import reidentification as reid
import risk_engine as re_engine

FACE_THROTTLE = 15


def _center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _match_persons(prev_states, current_bboxes, max_dist=100):
    assignment = {i: None for i in range(len(current_bboxes))}
    if not prev_states:
        return assignment
    prev_ids = list(prev_states.keys())
    prev_centers = [_center(prev_states[pid]["bbox"]) for pid in prev_ids]
    used = set()
    for i, bbox in enumerate(current_bboxes):
        cx, cy = _center(bbox)
        best_id, best_dist = None, float("inf")
        for j, pid in enumerate(prev_ids):
            if pid in used:
                continue
            px, py = prev_centers[j]
            d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if d < best_dist and d < max_dist:
                best_dist = d
                best_id = pid
        if best_id is not None:
            used.add(best_id)
        assignment[i] = best_id
    return assignment


def _crop_person(frame, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def main(source):
    detector.load_model()

    print("Building face database…")
    face_db = fr.build_database("known_faces")
    print(f"  {len(face_db)} known face(s) loaded.")

    backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY
    cap = cv2.VideoCapture(source, backend)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"ERROR: Cannot open source: {source}")
        return

    print("Feed open. Press 'q' to quit.")

    for _ in range(10):
        cap.read()

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        time.sleep(2.0)
        cap = cv2.VideoCapture(source, backend)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):
            cap.read()
        ret, first_frame = cap.read()
    if not ret:
        print("ERROR: Could not read first frame.")
        cap.release()
        return

    of.set_shelf_zone(first_frame)

    person_states: dict = {}
    lost_persons: dict = {}
    next_person_id = 0
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    prev_time = time.time()
    frame_count = 0
    alert_count = 0
    entry_count = 0
    exit_count = 0

    frame = first_frame

    while True:
        frame_count += 1
        now = time.time()
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        detections = detector.detect(frame)
        person_detections = [d for d in detections if d["label"] == "person"]
        person_bboxes = [d["bbox"] for d in person_detections]
        bag_bboxes = [
            d["bbox"] for d in detections
            if d["label"] in ("backpack", "handbag", "suitcase")
        ]

        stale_pids = [
            pid for pid, s in lost_persons.items()
            if frame_count - s["last_seen"] > reid.HOLD_FRAMES
        ]
        exit_count += len(stale_pids)
        lost_persons = {
            pid: s for pid, s in lost_persons.items()
            if pid not in stale_pids
        }

        assignment = _match_persons(person_states, person_bboxes)
        new_states = {}

        for i, bbox in enumerate(person_bboxes):
            pid = assignment[i]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            if pid is None:
                crop = _crop_person(frame, bbox)
                matched_pid, des = reid.reid_or_new(crop, lost_persons)

                if matched_pid is not None:
                    pid = matched_pid
                    state = lost_persons.pop(pid)
                    state["bbox"] = bbox
                    state["descriptor"] = des
                else:
                    pid = next_person_id
                    next_person_id += 1
                    entry_count += 1
                    state = {
                        "bbox": bbox,
                        "points": of.init_tracker(frame, bbox),
                        "speed_history": collections.deque(maxlen=120),
                        "position_history": collections.deque(maxlen=120),
                        "trail": collections.deque(maxlen=30),
                        "name": "Unknown",
                        "behavior_score": 0.0,
                        "risk_score": 0.0,
                        "face_frame": 0,
                        "descriptor": des,
                    }
            else:
                state = person_states[pid]
                state["bbox"] = bbox

                if state["points"] is not None and len(state["points"]) > 0:
                    good_prev, good_next = of.update(prev_gray, curr_gray, state["points"])
                    speed = of.compute_speed(good_prev, good_next)
                    state["speed_history"].append(speed)
                    if good_next is not None and len(good_next) > 0:
                        state["points"] = good_next.reshape(-1, 1, 2)
                    else:
                        state["points"] = of.init_tracker(frame, bbox)
                else:
                    state["points"] = of.init_tracker(frame, bbox)

                if frame_count % 10 == 0:
                    crop = _crop_person(frame, bbox)
                    state["descriptor"] = reid.extract_descriptor(crop)

            state["position_history"].append((cx, cy))
            state["trail"].append((cx, cy))
            state["behavior_score"] = of.compute_behavior_score(
                state["speed_history"], state["position_history"]
            )

            if frame_count - state["face_frame"] >= FACE_THROTTLE:
                state["face_frame"] = frame_count
                face_y2 = y1 + max(1, int((y2 - y1) * 0.4))
                face_crop = frame[y1:face_y2, x1:x2]
                state["name"] = fr.recognize(face_crop, face_db)

            state["risk_score"] = re_engine.compute_risk(state, bag_bboxes)
            new_states[pid] = state

        for pid, state in person_states.items():
            if pid not in new_states:
                state["last_seen"] = frame_count
                lost_persons[pid] = state

        person_states = new_states

        for pid, state in person_states.items():
            overlay.draw_person(frame, pid, state)
            overlay.draw_risk_bar(frame, state)
            overlay.draw_motion_trail(frame, state)

            name = state["name"]
            bscore = state["behavior_score"]
            rscore = state["risk_score"]
            reason = f"name={name} behavior={bscore:.2f}"
            if re_engine.maybe_alert(frame, pid, rscore, reason, now):
                alert_count += 1
                overlay.draw_alert_marker(frame, state)

        for d in detections:
            if d["label"] != "person":
                overlay.draw_bag(frame, d)

        overlay.draw_shelf_zone(frame, of.SHELF_ZONE)

        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        staff_ct = sum(1 for s in person_states.values() if s["name"] != "Unknown")
        unknown_ct = len(person_states) - staff_ct

        overlay.draw_hud(frame, {
            "fps": fps,
            "persons": len(person_states),
            "alerts": alert_count,
            "staff": staff_ct,
            "unknown": unknown_ct,
            "entries": entry_count,
            "exits": exit_count,
        })

        print(
            f"FPS:{fps:.1f} persons:{len(person_states)} "
            f"alerts:{alert_count} in:{entry_count} out:{exit_count}",
            end="\r",
        )

        cv2.imshow("OptiCam", frame)
        prev_gray = curr_gray

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if cv2.getWindowProperty("OptiCam", cv2.WND_PROP_VISIBLE) < 1:
            break

        ret, frame = cap.read()
        if not ret:
            print("\nEnd of feed.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OptiCam — Smart Retail Security & Analytics")
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (0, 1, …) or path to a video file",
    )
    args = parser.parse_args()

    src = args.source
    if src.isdigit():
        src = int(src)
    main(src)
