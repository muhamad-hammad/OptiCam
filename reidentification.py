import cv2

_orb = cv2.ORB_create()
_bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

REID_THRESHOLD = 60   # avg Hamming distance; lower = tighter match
HOLD_FRAMES = 30      # keep lost person in memory this many frames


def extract_descriptor(crop):
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, des = _orb.detectAndCompute(gray, None)
    return des


def match_score(des1, des2):
    if des1 is None or des2 is None:
        return float("inf")
    if len(des1) == 0 or len(des2) == 0:
        return float("inf")
    matches = _bf.match(des1, des2)
    if not matches:
        return float("inf")
    return sum(m.distance for m in matches) / len(matches)


def reid_or_new(crop, lost_persons):
    """Compare crop against recently-lost persons. Returns (matched_pid, descriptor)."""
    des = extract_descriptor(crop)
    best_pid, best_score = None, float("inf")

    for pid, state in lost_persons.items():
        score = match_score(des, state.get("descriptor"))
        if score < best_score:
            best_score = score
            best_pid = pid

    if best_pid is not None and best_score < REID_THRESHOLD:
        return best_pid, des
    return None, des
