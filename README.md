# OptiCam

Real-time retail security: detects people, recognises staff, tracks behaviour, and flags suspicious activity — runs locally on CPU.

## Setup

Requires Python 3.10+

```bash
python -m venv venv
venv\Scripts\activate        # Windows / source venv/bin/activate on macOS-Linux
pip install -r requirements.txt
```

## Run

```bash
python main.py                        # webcam
python main.py --source 0             # explicit index
python main.py --source video.mp4     # file
```

On first launch, draw a shelf zone with the mouse and press **Space** to confirm (or **C** to skip). Press **q** to quit.

## Known Staff

Drop one photo per person into `known_faces/` named `firstname.jpg`. Matched faces show as **Staff: name**.

## Risk Score

```
risk = (is_unknown × 0.4) + (behaviour × 0.4) + (bag_interaction × 0.2)
```

| Score | Level | Colour |
|-------|-------|--------|
| 0.0 – 0.3 | Normal | Green |
| 0.3 – 0.6 | Watch | Yellow |
| 0.6 – 1.0 | Alert | Red |

Alerts save a frame snapshot + log entry to `alerts/`.

## Tests

```bash
python tests.py
```
