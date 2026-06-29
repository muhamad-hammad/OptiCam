import sys
import types
import os
import unittest
import collections
import numpy as np

# ── stubs (must precede all project imports) ───────────────────────────────────

class _FakeORB:
    def detectAndCompute(self, img, mask):
        return [], None

class _FakeBF:
    def match(self, d1, d2):
        return []

_cv2 = types.ModuleType("cv2")
_cv2.COLOR_BGR2GRAY = 6
_cv2.NORM_HAMMING = 6
_cv2.FONT_HERSHEY_SIMPLEX = 0
_cv2.ORB_create = lambda *a, **k: _FakeORB()
_cv2.BFMatcher = lambda *a, **k: _FakeBF()
_cv2.goodFeaturesToTrack = lambda *a, **k: None
_cv2.calcOpticalFlowPyrLK = lambda *a, **k: (None, None, None)
_cv2.cvtColor = lambda img, code: img[:, :, 0] if len(img.shape) == 3 else img
_cv2.imwrite = lambda *a, **k: True
_cv2.rectangle = lambda *a, **k: None
_cv2.putText = lambda *a, **k: None
_cv2.circle = lambda *a, **k: None
_cv2.selectROI = lambda *a, **k: (0, 0, 0, 0)
_cv2.destroyWindow = lambda *a, **k: None
_cv2.VideoCapture = lambda *a, **k: None
sys.modules["cv2"] = _cv2

_ult = types.ModuleType("ultralytics")
_ult.YOLO = lambda path: None
sys.modules["ultralytics"] = _ult

_df = types.ModuleType("deepface")
_df.DeepFace = types.SimpleNamespace(
    represent=lambda *a, **k: [{"embedding": [0.0] * 128}]
)
sys.modules["deepface"] = _df

os.makedirs("alerts", exist_ok=True)

import risk_engine
import optical_flow
import reidentification as reid
import main as m


# ── risk_engine: _bbox_overlap ─────────────────────────────────────────────────

class TestBboxOverlap(unittest.TestCase):
    def test_overlapping(self):
        self.assertTrue(risk_engine._bbox_overlap((0, 0, 10, 10), (5, 5, 15, 15)))

    def test_not_overlapping(self):
        self.assertFalse(risk_engine._bbox_overlap((0, 0, 5, 5), (10, 10, 20, 20)))

    def test_adjacent_edges_no_overlap(self):
        self.assertFalse(risk_engine._bbox_overlap((0, 0, 5, 5), (5, 0, 10, 5)))

    def test_contained(self):
        self.assertTrue(risk_engine._bbox_overlap((0, 0, 20, 20), (5, 5, 10, 10)))


# ── risk_engine: risk_level ────────────────────────────────────────────────────

class TestRiskLevel(unittest.TestCase):
    def test_normal(self):
        level, _ = risk_engine.risk_level(0.0)
        self.assertEqual(level, "normal")

    def test_watch(self):
        level, _ = risk_engine.risk_level(0.45)
        self.assertEqual(level, "watch")

    def test_alert(self):
        level, _ = risk_engine.risk_level(0.8)
        self.assertEqual(level, "alert")

    def test_boundary_normal_watch(self):
        level, _ = risk_engine.risk_level(0.3)
        self.assertEqual(level, "watch")

    def test_boundary_watch_alert(self):
        level, _ = risk_engine.risk_level(0.6)
        self.assertEqual(level, "alert")


# ── risk_engine: compute_risk ──────────────────────────────────────────────────

class TestComputeRisk(unittest.TestCase):
    def _p(self, name, behavior=0.0, bbox=(0, 0, 10, 10)):
        return {"name": name, "behavior_score": behavior, "bbox": bbox}

    def test_known_no_behavior(self):
        self.assertAlmostEqual(risk_engine.compute_risk(self._p("Alice"), []), 0.0)

    def test_unknown_no_behavior(self):
        self.assertAlmostEqual(risk_engine.compute_risk(self._p("Unknown"), []), 0.4)

    def test_unknown_max_behavior(self):
        self.assertAlmostEqual(
            risk_engine.compute_risk(self._p("Unknown", behavior=1.0), []), 0.8
        )

    def test_unknown_with_bag_overlap(self):
        self.assertAlmostEqual(
            risk_engine.compute_risk(self._p("Unknown"), [(0, 0, 5, 5)]), 0.6
        )

    def test_clamped_to_1(self):
        r = risk_engine.compute_risk(self._p("Unknown", behavior=1.0), [(0, 0, 5, 5)])
        self.assertAlmostEqual(r, 1.0)

    def test_known_person_no_bag_interaction(self):
        # bag overlap only counted for unknown persons
        r = risk_engine.compute_risk(self._p("Alice"), [(0, 0, 5, 5)])
        self.assertAlmostEqual(r, 0.0)


# ── optical_flow: compute_speed ────────────────────────────────────────────────

class TestComputeSpeed(unittest.TestCase):
    def test_stationary(self):
        pts = np.array([[0, 0], [10, 10]], dtype=float)
        self.assertAlmostEqual(optical_flow.compute_speed(pts, pts), 0.0)

    def test_known_distance(self):
        prev = np.array([[0, 0], [0, 0]], dtype=float)
        curr = np.array([[3, 4], [3, 4]], dtype=float)
        self.assertAlmostEqual(optical_flow.compute_speed(prev, curr), 5.0)

    def test_none_returns_zero(self):
        self.assertEqual(optical_flow.compute_speed(None, None), 0.0)

    def test_empty_returns_zero(self):
        self.assertEqual(
            optical_flow.compute_speed(np.array([]), np.array([])), 0.0
        )


# ── optical_flow: _count_direction_changes ─────────────────────────────────────

class TestDirectionChanges(unittest.TestCase):
    def test_straight_line(self):
        pts = [(i, 0) for i in range(10)]
        self.assertEqual(optical_flow._count_direction_changes(pts), 0)

    def test_back_and_forth(self):
        pts = [(0, 0), (1, 0), (0, 0), (1, 0), (0, 0)]
        self.assertGreater(optical_flow._count_direction_changes(pts), 0)

    def test_too_short_returns_zero(self):
        self.assertEqual(optical_flow._count_direction_changes([(0, 0), (1, 0)]), 0)

    def test_single_point(self):
        self.assertEqual(optical_flow._count_direction_changes([(0, 0)]), 0)


# ── optical_flow: compute_behavior_score ──────────────────────────────────────

class TestBehaviorScore(unittest.TestCase):
    def test_insufficient_history_returns_zero(self):
        sh = collections.deque([1.0] * 10, maxlen=120)
        ph = collections.deque([(0, 0)] * 10, maxlen=120)
        self.assertEqual(optical_flow.compute_behavior_score(sh, ph), 0.0)

    def test_running_adds_score(self):
        sh = collections.deque([10.0] * 30, maxlen=120)
        ph = collections.deque([(i, 0) for i in range(60)], maxlen=120)
        self.assertGreater(optical_flow.compute_behavior_score(sh, ph), 0.0)

    def test_score_clamped_to_1(self):
        optical_flow.SHELF_ZONE = (0, 0, 9999, 9999)
        sh = collections.deque([0.5] * 30, maxlen=120)
        ph = collections.deque([(0, 0), (10, 10)] * 60, maxlen=120)
        score = optical_flow.compute_behavior_score(sh, ph)
        self.assertLessEqual(score, 1.0)
        optical_flow.SHELF_ZONE = None

    def test_loitering_outside_shelf_still_scores(self):
        optical_flow.SHELF_ZONE = None
        sh = collections.deque([0.5] * 30, maxlen=120)
        ph = collections.deque([(5, 5)] * 61, maxlen=120)
        score = optical_flow.compute_behavior_score(sh, ph)
        self.assertGreater(score, 0.0)
        optical_flow.SHELF_ZONE = None


# ── main: _center ──────────────────────────────────────────────────────────────

class TestCenter(unittest.TestCase):
    def test_square(self):
        self.assertEqual(m._center((0, 0, 10, 10)), (5.0, 5.0))

    def test_rect(self):
        self.assertEqual(m._center((2, 4, 8, 12)), (5.0, 8.0))

    def test_zero_bbox(self):
        self.assertEqual(m._center((0, 0, 0, 0)), (0.0, 0.0))


# ── main: _match_persons ───────────────────────────────────────────────────────

class TestMatchPersons(unittest.TestCase):
    def test_no_prev_states(self):
        result = m._match_persons({}, [(0, 0, 10, 10)])
        self.assertIsNone(result[0])

    def test_close_match(self):
        prev = {42: {"bbox": (0, 0, 10, 10)}}
        result = m._match_persons(prev, [(1, 1, 11, 11)])
        self.assertEqual(result[0], 42)

    def test_too_far_no_match(self):
        prev = {42: {"bbox": (0, 0, 10, 10)}}
        result = m._match_persons(prev, [(500, 500, 510, 510)])
        self.assertIsNone(result[0])

    def test_multiple_persons_distinct_assignment(self):
        prev = {
            1: {"bbox": (0, 0, 10, 10)},
            2: {"bbox": (200, 200, 210, 210)},
        }
        bboxes = [(1, 1, 11, 11), (201, 201, 211, 211)]
        result = m._match_persons(prev, bboxes)
        self.assertEqual(result[0], 1)
        self.assertEqual(result[1], 2)


# ── main: _crop_person ─────────────────────────────────────────────────────────

class TestCropPerson(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)

    def test_valid_crop_shape(self):
        crop = m._crop_person(self.frame, (10, 10, 50, 50))
        self.assertEqual(crop.shape, (40, 40, 3))

    def test_out_of_bounds_clamped(self):
        crop = m._crop_person(self.frame, (-5, -5, 20, 20))
        self.assertIsNotNone(crop)

    def test_zero_area_returns_none(self):
        self.assertIsNone(m._crop_person(self.frame, (10, 10, 10, 10)))

    def test_inverted_bbox_returns_none(self):
        self.assertIsNone(m._crop_person(self.frame, (50, 50, 10, 10)))


# ── reidentification: match_score ─────────────────────────────────────────────

class TestMatchScore(unittest.TestCase):
    def test_none_descriptors(self):
        self.assertEqual(reid.match_score(None, None), float("inf"))

    def test_one_none(self):
        self.assertEqual(reid.match_score(np.array([1]), None), float("inf"))

    def test_empty_descriptor(self):
        self.assertEqual(
            reid.match_score(np.array([]), np.array([])), float("inf")
        )


# ── reidentification: reid_or_new ─────────────────────────────────────────────

class TestReidOrNew(unittest.TestCase):
    def test_no_lost_persons_returns_none_pid(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        pid, des = reid.reid_or_new(frame, {})
        self.assertIsNone(pid)

    def test_none_crop(self):
        pid, des = reid.reid_or_new(None, {})
        self.assertIsNone(pid)
        self.assertIsNone(des)

    def test_returns_descriptor(self):
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        _, des = reid.reid_or_new(frame, {})
        # stub ORB returns None descriptor; just verify it doesn't crash
        self.assertIsNone(des)


# ── compound: full risk pipeline ──────────────────────────────────────────────

class TestRiskPipeline(unittest.TestCase):
    def test_unknown_erratic_person_reaches_watch_or_alert(self):
        speeds = collections.deque([10.0] * 60, maxlen=120)
        positions = collections.deque(
            [(0, 0), (10, 10), (0, 0), (10, 10)] * 20, maxlen=120
        )
        behavior = optical_flow.compute_behavior_score(speeds, positions)
        state = {"name": "Unknown", "behavior_score": behavior, "bbox": (0, 0, 100, 200)}
        risk = risk_engine.compute_risk(state, [])
        level, _ = risk_engine.risk_level(risk)
        self.assertIn(level, ("watch", "alert"))

    def test_known_slow_staff_stays_normal(self):
        speeds = collections.deque([1.0] * 60, maxlen=120)
        positions = collections.deque([(i, i) for i in range(60)], maxlen=120)
        behavior = optical_flow.compute_behavior_score(speeds, positions)
        state = {"name": "Alice", "behavior_score": behavior, "bbox": (0, 0, 50, 100)}
        risk = risk_engine.compute_risk(state, [])
        level, _ = risk_engine.risk_level(risk)
        self.assertEqual(level, "normal")

    def test_unknown_with_bag_interaction_escalates(self):
        speeds = collections.deque([1.0] * 60, maxlen=120)
        positions = collections.deque([(5, 5)] * 61, maxlen=120)
        behavior = optical_flow.compute_behavior_score(speeds, positions)
        state = {"name": "Unknown", "behavior_score": behavior, "bbox": (0, 0, 20, 20)}
        risk = risk_engine.compute_risk(state, [(0, 0, 10, 10)])
        self.assertGreater(risk, 0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
