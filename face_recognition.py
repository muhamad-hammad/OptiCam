import numpy as np
from pathlib import Path
from deepface import DeepFace


def build_database(known_faces_dir="known_faces"):
    database = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img_path in Path(known_faces_dir).glob(ext):
            name = img_path.stem
            try:
                result = DeepFace.represent(
                    str(img_path), model_name="Facenet", enforce_detection=False
                )
                database[name] = np.array(result[0]["embedding"])
                print(f"  Loaded face: {name}")
            except Exception as e:
                print(f"  Warning: could not embed {img_path}: {e}")
    return database


def recognize(face_crop, database, threshold=10.0):
    if not database or face_crop is None or face_crop.size == 0:
        return "Unknown"
    try:
        result = DeepFace.represent(
            face_crop, model_name="Facenet", enforce_detection=False
        )
        query = np.array(result[0]["embedding"])
        best_name = "Unknown"
        best_dist = float("inf")
        for name, emb in database.items():
            dist = float(np.linalg.norm(query - emb))
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name if best_dist < threshold else "Unknown"
    except Exception:
        return "Unknown"
