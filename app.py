#!/usr/bin/env python3
"""
Face Recognition & Presence Logger Web App
Recognizes known faces (and logs distinct unknown faces once per day with cropped
snapshots) on a configurable live camera or video feed, tracks active presence,
records left_at on departure, and supports promoting unknown snapshots into known people.
"""

from datetime import date, datetime
import json
from pathlib import Path
import pickle
import shutil
import time

import cv2
import face_recognition
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
import numpy as np
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["SECRET_KEY"] = "face-recognition-logger-2026"
app.config["UPLOAD_FOLDER"] = "images"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max file size
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

# Paths
IMAGES_DIR = Path("images")
ENCODINGS_DIR = Path("encodings")
LOGS_DIR = Path("logs")
SNAPSHOTS_DIR = LOGS_DIR / "unknown_snapshots"
ENCODINGS_FILE = ENCODINGS_DIR / "known_faces.pkl"
LOGS_FILE = LOGS_DIR / "recognition_log.json"

IMAGES_DIR.mkdir(exist_ok=True)
ENCODINGS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)
SNAPSHOTS_DIR.mkdir(exist_ok=True)

# Global state for video stream and recognition
camera = None
known_encodings = []
known_names = []
known_encodings_np = np.empty((0, 128), dtype=np.float64)
total_known_people_count = 0
recognition_active = False

# Recognition log state: {date_str: [ { "name": ..., "confidence": ..., "time": ..., "status": ..., "left_at": ..., "note": ..., "snapshot": ... } ]}
recognition_logs = {}

# Per-known-person presence state in memory
seen_frame_counts = {}  # {person_name: int}
last_active_time = {}  # {person_name: datetime}
active_people = set()  # {person_name} currently in feed

# Track distinct unknown faces seen today so the same unknown is not logged twice:
# [{"encoding": np.ndarray, "log_index": int | None, "last_seen": datetime, "active": bool, "frames": int}]
unknown_tracks = []

# Real-time recognition status for UI / feedback
current_recognition_status = {
    "faces_detected": [],  # List of {name, confidence}
    "no_face": False,
    "too_dark": False,
    "brightness": 0.0,
    "last_update": None,
}

# Configurable settings
SETTINGS = {
    "camera_source": 0,  # 0 = built-in cam, 1/2 = external/virtual cam, or stream/video path
    "confidence_threshold": 0.45,  # Allows up to 0.55 distance (1.0 - threshold)
    "duplicate_cooldown": 300,  # Kept for compatibility; each face is logged once per day
    "confirm_frames": 1,  # Frames needed before logging/activating (1 for fastest feedback)
    "leave_grace_seconds": 8.0,  # Seconds absent before marking status='left' and saving left_at
    "enable_welcome_msg": True,
    "auto_face_detection": True,
    "min_face_size": 0.02,
}

DETECT_SCALE = 0.4
INV_DETECT_SCALE = 1.0 / DETECT_SCALE
MAX_MISSED_PASSES = 3  # Hold last tracked boxes across up to 2 brief missed passes


def normalize_camera_source(source):
  """Convert numeric strings to int indices and keep stream URLs/paths as strings."""
  if isinstance(source, bool):
    return 0
  if isinstance(source, int):
    return source
  if isinstance(source, str):
    trimmed = source.strip()
    if not trimmed:
      return 0
    if trimmed.lstrip("-").isdigit():
      return int(trimmed)
    return trimmed
  return 0


def allowed_file(filename: str) -> bool:
  return (
      "." in filename
      and filename.rsplit(".", 1)[1].lower()
      in app.config["ALLOWED_EXTENSIONS"]
  )


def refresh_people_count() -> int:
  """Count known person folders in images/."""
  global total_known_people_count
  total_known_people_count = sum(
      1 for p in IMAGES_DIR.iterdir() if p.is_dir()
  )
  return total_known_people_count


def load_encodings() -> bool:
  """Load face encodings from disk and prepare NumPy array for fast distance checks."""
  global known_encodings, known_names, known_encodings_np

  if ENCODINGS_FILE.exists():
    try:
      with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
        known_encodings = data.get("encodings", [])
        known_names = data.get("names", [])
        known_encodings_np = (
            np.asarray(known_encodings, dtype=np.float64)
            if known_encodings
            else np.empty((0, 128), dtype=np.float64)
        )
        return True
    except Exception as e:
      print(f"Error loading encodings: {e}")
      known_encodings_np = np.empty((0, 128), dtype=np.float64)
      return False
  known_encodings_np = np.empty((0, 128), dtype=np.float64)
  return False


def save_encodings() -> None:
  """Save face encodings to disk."""
  data = {
      "encodings": known_encodings,
      "names": known_names,
      "num_faces": len(known_names),
  }
  with open(ENCODINGS_FILE, "wb") as f:
    pickle.dump(data, f)


def load_logs() -> None:
  """Load persisted recognition notes from disk."""
  global recognition_logs
  if LOGS_FILE.exists():
    try:
      with open(LOGS_FILE, "r", encoding="utf-8") as f:
        recognition_logs = json.load(f)
    except Exception as e:
      print(f"Error loading recognition logs: {e}")
      recognition_logs = {}


def save_logs() -> None:
  """Persist recognition notes to disk."""
  try:
    with open(LOGS_FILE, "w", encoding="utf-8") as f:
      json.dump(recognition_logs, f, indent=2)
  except Exception as e:
    print(f"Error saving recognition logs: {e}")


def save_unknown_snapshot(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    now_dt: datetime,
) -> str | None:
  """Crop an unknown face with padding and save to logs/unknown_snapshots/."""
  if frame is None or frame.size == 0:
    return None

  top, right, bottom, left = box
  img_h, img_w = frame.shape[:2]
  box_w = max(1, right - left)
  box_h = max(1, bottom - top)

  pad_x = int(box_w * 0.45)
  pad_y = int(box_h * 0.45)

  x1 = max(0, left - pad_x)
  y1 = max(0, top - pad_y)
  x2 = min(img_w, right + pad_x)
  y2 = min(img_h, bottom + pad_y)

  if x2 <= x1 or y2 <= y1:
    return None

  crop = frame[y1:y2, x1:x2]
  filename = f"unknown_{now_dt.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
  out_path = SNAPSHOTS_DIR / filename

  try:
    if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
      return f"unknown_snapshots/{filename}"
  except Exception as e:
    print(f"Error saving unknown snapshot {filename}: {e}")
  return None


def get_or_create_person_note(
    person_name: str,
    confidence: float,
    now_dt: datetime,
) -> dict:
  """Log a known face once for today, or mark an existing entry active again."""
  today = str(date.today())
  if today not in recognition_logs:
    recognition_logs[today] = []

  existing = next(
      (
          item
          for item in recognition_logs[today]
          if item.get("name") == person_name
      ),
      None,
  )

  note_text = f"Recognized {person_name} ({confidence:.0f}%)"

  if existing is None:
    entry = {
        "name": person_name,
        "confidence": round(confidence, 1),
        "time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "active",
        "left_at": None,
        "note": note_text,
        "snapshot": None,
    }
    recognition_logs[today].append(entry)
    save_logs()
    return entry

  changed = False
  if existing.get("status") != "active":
    existing["status"] = "active"
    existing["left_at"] = None
    changed = True
  if round(confidence, 1) > float(existing.get("confidence", 0.0)):
    existing["confidence"] = round(confidence, 1)
    existing["note"] = note_text
    changed = True
  if changed:
    save_logs()
  return existing


def handle_unknown_face(
    face_encoding: np.ndarray,
    clean_frame: np.ndarray,
    box: tuple[int, int, int, int],
    now_dt: datetime,
    threshold: float,
    confirm_needed: int,
) -> tuple[bool, bool]:
  """Match against known unknown tracks; log & snapshot only if distinct.

  Returns (is_active, is_new_entry).
  """
  today = str(date.today())
  if today not in recognition_logs:
    recognition_logs[today] = []

  if unknown_tracks:
    seen_encs = np.asarray(
        [t["encoding"] for t in unknown_tracks], dtype=np.float64
    )
    distances = np.linalg.norm(seen_encs - face_encoding, axis=1)
    min_idx = int(np.argmin(distances))
    if float(distances[min_idx]) <= threshold:
      track = unknown_tracks[min_idx]
      track["last_seen"] = now_dt
      track["frames"] = track.get("frames", 0) + 1
      is_ready = track["frames"] >= confirm_needed
      log_idx = track.get("log_index")

      if (
          is_ready
          and log_idx is not None
          and log_idx < len(recognition_logs[today])
      ):
        entry = recognition_logs[today][log_idx]
        if not track["active"] or entry.get("status") != "active":
          entry["status"] = "active"
          entry["left_at"] = None
          save_logs()
        track["active"] = True
      return track["active"] or is_ready, False

  # Distinct unknown face
  track_idx = len(unknown_tracks)
  new_track = {
      "encoding": face_encoding,
      "log_index": None,
      "last_seen": now_dt,
      "active": False,
      "frames": 1,
  }
  unknown_tracks.append(new_track)

  if new_track["frames"] < confirm_needed:
    return False, False

  snapshot_path = save_unknown_snapshot(clean_frame, box, now_dt)
  entry = {
      "name": "Unknown",
      "confidence": 0.0,
      "time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
      "status": "active",
      "left_at": None,
      "note": f"Unknown face #{track_idx + 1} detected",
      "snapshot": snapshot_path,
  }
  recognition_logs[today].append(entry)
  new_track["log_index"] = len(recognition_logs[today]) - 1
  new_track["active"] = True
  save_logs()
  return True, True


def mark_departed_people(now_dt: datetime, grace_seconds: float = 8.0) -> None:
  """Mark known and unknown faces absent for at least grace_seconds as left."""
  today = str(date.today())
  entries = recognition_logs.get(today, [])
  changed = False

  for person_name in list(active_people):
    last_dt = last_active_time.get(person_name)
    if (
        last_dt is None
        or (now_dt - last_dt).total_seconds() >= grace_seconds
    ):
      active_people.discard(person_name)
      seen_frame_counts[person_name] = 0
      left_timestamp = now_dt.strftime("%Y-%m-%d %H:%M:%S")
      for item in entries:
        if item.get("name") == person_name and item.get("status") == "active":
          item["status"] = "left"
          item["left_at"] = left_timestamp
          changed = True

  for track in unknown_tracks:
    if (
        track.get("active")
        and (now_dt - track["last_seen"]).total_seconds() >= grace_seconds
    ):
      track["active"] = False
      track["frames"] = 0
      log_idx = track.get("log_index")
      if log_idx is not None and log_idx < len(entries):
        entry = entries[log_idx]
        if entry.get("status") == "active":
          entry["status"] = "left"
          entry["left_at"] = now_dt.strftime("%Y-%m-%d %H:%M:%S")
          changed = True

  if changed:
    save_logs()


def add_custom_note_entry(
    name: str, note_text: str, confidence: float = 100.0
) -> dict:
  """Append a manual note entry to today's log."""
  today = str(date.today())
  if today not in recognition_logs:
    recognition_logs[today] = []

  now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
  person_label = name or "Observed"
  entry = {
      "name": person_label,
      "confidence": round(confidence, 1),
      "time": now_str,
      "status": "active" if person_label in active_people else "note",
      "left_at": None,
      "note": note_text or f"Note for {person_label}",
      "snapshot": None,
  }
  recognition_logs[today].append(entry)
  save_logs()
  return entry


def rebuild_all_encodings() -> int:
  """Rebuild all face encodings from images/<person_name>/ folders."""
  global known_encodings, known_names

  known_encodings = []
  known_names = []
  total_encoded = 0

  for person_dir in sorted(IMAGES_DIR.iterdir()):
    if person_dir.is_dir():
      person_name = person_dir.name
      for img_file in sorted(person_dir.glob("*.*")):
        if img_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
          try:
            image = face_recognition.load_image_file(str(img_file))
            locs = face_recognition.face_locations(
                image, number_of_times_to_upsample=1
            )
            encs = (
                face_recognition.face_encodings(image, locs)
                if locs
                else face_recognition.face_encodings(image)
            )
            if encs:
              known_encodings.append(encs[0])
              known_names.append(person_name)
              total_encoded += 1
          except Exception as e:
            print(f"Error encoding {img_file}: {e}")

  save_encodings()
  load_encodings()
  refresh_people_count()
  return total_encoded


def get_all_people():
  """Return sorted list of known people and their reference photos."""
  people = []
  for person_dir in IMAGES_DIR.iterdir():
    if person_dir.is_dir():
      images = [
          img
          for img in person_dir.glob("*.*")
          if img.suffix.lower() in {".jpg", ".jpeg", ".png"}
      ]
      people.append({
          "name": person_dir.name,
          "image_count": len(images),
          "images": sorted([img.name for img in images]),
      })
  return sorted(people, key=lambda x: x["name"].lower())


def open_camera(source=0):
  """Open camera index (int) or stream/video path (str) with low buffer lag."""
  source = normalize_camera_source(source)
  if isinstance(source, int):
    if source < 0:
      return cv2.VideoCapture()
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    if not cap.isOpened():
      cap.release()
      cap = cv2.VideoCapture(source)
  else:
    cap = cv2.VideoCapture(str(source))

  if cap.isOpened():
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
  return cap


@app.route("/")
def index():
  """Main dashboard page."""
  return render_template("dashboard.html")


@app.route("/api/people")
def api_people():
  """List known people and reference photo counts."""
  people = get_all_people()
  return jsonify({"people": people, "total": len(people)})


@app.route("/api/person/add", methods=["POST"])
def api_add_person():
  """Add a known person with reference face photos."""
  person_name = (request.form.get("name") or "").strip()
  if not person_name:
    return jsonify({"error": "Name is required"}), 400

  person_dir = IMAGES_DIR / person_name
  if person_dir.exists():
    return jsonify({"error": "Person already exists"}), 400

  person_dir.mkdir(parents=True)
  files = request.files.getlist("photos")
  saved_count = 0
  rejected_files = []

  for idx, file in enumerate(files):
    if file and allowed_file(file.filename):
      filename = secure_filename(file.filename)
      ext = filename.rsplit(".", 1)[1].lower()
      temp_path = person_dir / f"temp_{idx}.{ext}"
      file.save(temp_path)

      if SETTINGS.get("auto_face_detection", True):
        try:
          image = face_recognition.load_image_file(str(temp_path))
          face_locations = face_recognition.face_locations(image)
          if face_locations:
            img_h, img_w = image.shape[:2]
            top, right, bottom, left = face_locations[0]
            face_ratio = ((right - left) * (bottom - top)) / float(img_w * img_h)
            if face_ratio >= SETTINGS.get("min_face_size", 0.02):
              new_name = f"{person_name}_{saved_count + 1:03d}.{ext}"
              temp_path.rename(person_dir / new_name)
              saved_count += 1
            else:
              temp_path.unlink(missing_ok=True)
              rejected_files.append(f"{filename} (face too small)")
          else:
            temp_path.unlink(missing_ok=True)
            rejected_files.append(f"{filename} (no face detected)")
        except Exception as e:
          print(f"Error processing {filename}: {e}")
          temp_path.unlink(missing_ok=True)
          rejected_files.append(f"{filename} (error)")
      else:
        new_name = f"{person_name}_{saved_count + 1:03d}.{ext}"
        temp_path.rename(person_dir / new_name)
        saved_count += 1

  if saved_count == 0:
    shutil.rmtree(person_dir, ignore_errors=True)
    return (
        jsonify({
            "error": "No valid face photos saved",
            "rejected": rejected_files,
        }),
        400,
    )

  encoded = rebuild_all_encodings()
  return jsonify({
      "success": True,
      "message": f"Added {person_name} ({saved_count} photos)",
      "saved": saved_count,
      "total_encodings": encoded,
      "rejected": rejected_files,
  })


@app.route("/api/person/<person_name>/delete", methods=["DELETE"])
def api_delete_person(person_name):
  """Remove a known person and rebuild encodings."""
  person_dir = IMAGES_DIR / person_name
  if not person_dir.exists() or not person_dir.is_dir():
    return jsonify({"error": "Person not found"}), 404

  shutil.rmtree(person_dir)
  rebuild_all_encodings()
  return jsonify({"success": True, "message": f"Deleted {person_name}"})


@app.route("/api/encodings/rebuild", methods=["POST"])
def api_rebuild_encodings():
  """Rebuild face encodings from images/."""
  total = rebuild_all_encodings()
  return jsonify(
      {"success": True, "message": f"Rebuilt encodings for {total} face images"}
  )


@app.route("/images/<person_name>/<photo_name>")
def serve_image(person_name, photo_name):
  """Serve reference face images."""
  return send_from_directory(IMAGES_DIR / person_name, photo_name)


@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename):
  """Serve saved unknown face snapshots."""
  return send_from_directory(LOGS_DIR, filename)


@app.route("/api/snapshot/promote", methods=["POST"])
def api_promote_snapshot():
  """Save an unknown snapshot into images/<person_name>/ and rebuild encodings."""
  data = request.get_json(silent=True) or {}
  raw_name = (data.get("name") or "").strip()
  raw_snapshot = (data.get("snapshot") or "").strip()

  if not raw_name:
    return jsonify({"error": "Person name is required"}), 400
  if not raw_snapshot:
    return jsonify({"error": "Snapshot path is required"}), 400

  person_name = Path(raw_name).name.strip()
  if not person_name or person_name in {".", ".."}:
    return jsonify({"error": "Invalid person name"}), 400

  cleaned_rel = raw_snapshot.replace("\\", "/").lstrip("/")
  if cleaned_rel.startswith("unknown_snapshots/"):
    cleaned_rel = cleaned_rel[len("unknown_snapshots/") :]

  snap_filename = Path(cleaned_rel).name
  src_path = (SNAPSHOTS_DIR / snap_filename).resolve()
  if src_path.parent != SNAPSHOTS_DIR.resolve() or not src_path.exists():
    return jsonify({"error": "Snapshot file not found"}), 404

  person_dir = IMAGES_DIR / person_name
  person_dir.mkdir(parents=True, exist_ok=True)

  ext = (
      src_path.suffix.lower()
      if src_path.suffix.lower() in {".jpg", ".jpeg", ".png"}
      else ".jpg"
  )
  existing_count = len(list(person_dir.glob("*.*")))
  dest_path = person_dir / f"{person_name}_{existing_count + 1:03d}{ext}"
  while dest_path.exists():
    existing_count += 1
    dest_path = person_dir / f"{person_name}_{existing_count + 1:03d}{ext}"

  try:
    shutil.copy2(src_path, dest_path)
  except Exception as e:
    return jsonify({"error": f"Failed to copy snapshot: {e}"}), 500

  if SETTINGS.get("auto_face_detection", True):
    try:
      image = face_recognition.load_image_file(str(dest_path))
      locs = face_recognition.face_locations(
          image, number_of_times_to_upsample=1
      )
      encs = (
          face_recognition.face_encodings(image, locs)
          if locs
          else face_recognition.face_encodings(image)
      )
      if not encs:
        dest_path.unlink(missing_ok=True)
        return (
            jsonify(
                {"error": "Could not extract face features from snapshot"}
            ),
            400,
        )
    except Exception as e:
      dest_path.unlink(missing_ok=True)
      return (
          jsonify({"error": f"Could not process snapshot image: {e}"}),
          400,
      )

  total_encodings = rebuild_all_encodings()

  today = str(date.today())
  for item in recognition_logs.get(today, []):
    if item.get("snapshot") and Path(item["snapshot"]).name == snap_filename:
      item["note"] = f"Promoted snapshot to {person_name}"
  save_logs()

  return jsonify({
      "success": True,
      "message": (
          f"Saved snapshot to images/{person_name}/{dest_path.name} and rebuilt"
          f" {total_encodings} encodings."
      ),
      "person": person_name,
      "saved_image": str(dest_path),
      "total_encodings": total_encodings,
  })


def generate_frames():
  """Generate MJPEG frames with 0.4x detection and brief-miss hold stability."""
  global camera, known_encodings, known_names, known_encodings_np, current_recognition_status

  if camera is not None and camera.isOpened():
    camera.release()

  active_source = normalize_camera_source(SETTINGS.get("camera_source", 0))
  camera = open_camera(active_source)
  time.sleep(0.1)
  load_encodings()
  refresh_people_count()

  today = str(date.today())
  if today not in recognition_logs:
    recognition_logs[today] = []

  frame_idx = 0
  missed_detection_passes = 0
  # Each item: (top, right, bottom, left, name, confidence, color, is_active)
  tracked_faces = []
  just_logged_names = set()

  try:
    while True:
      desired_source = normalize_camera_source(SETTINGS.get("camera_source", 0))
      if desired_source != active_source:
        if camera is not None and camera.isOpened():
          camera.release()
        active_source = desired_source
        camera = open_camera(active_source)
        tracked_faces = []
        missed_detection_passes = 0
        seen_frame_counts.clear()
        time.sleep(0.15)
        continue

      if not camera or not camera.isOpened():
        camera = open_camera(active_source)
        time.sleep(0.2)
        continue

      success, frame = camera.read()
      if not success or frame is None:
        if isinstance(active_source, str) and Path(active_source).is_file():
          camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
          time.sleep(0.05)
          continue
        time.sleep(0.05)
        continue

      height, width = frame.shape[:2]
      current_time = datetime.now()
      frame_idx += 1

      if not recognition_active:
        tracked_faces = []
        missed_detection_passes = 0
        mark_departed_people(current_time, grace_seconds=0.0)
        cv2.putText(
            frame,
            "Recognition Paused - Click START",
            (40, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
        )
        ret, buffer = cv2.imencode(".jpg", frame)
        if ret:
          yield (
              b"--frame\r\n"
              b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
          )
        time.sleep(0.05)
        continue

      confirm_needed = max(1, int(SETTINGS.get("confirm_frames", 1)))
      grace_seconds = float(SETTINGS.get("leave_grace_seconds", 8.0))
      match_threshold = 1.0 - float(SETTINGS["confidence_threshold"])

      # Run face detection + encoding every 3rd frame at 0.4x scale
      if frame_idx % 3 == 0 or not tracked_faces:
        clean_frame = frame.copy()
        small_frame = cv2.resize(
            frame, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE
        )
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(
            rgb_small_frame, model="hog"
        )
        face_encodings = (
            face_recognition.face_encodings(
                rgb_small_frame, face_locations, num_jitters=1
            )
            if face_locations
            else []
        )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))

        if not face_locations:
          missed_detection_passes += 1
          just_logged_names = set()
          # Hold previous tracked_faces across brief missed passes to avoid UI flicker
          if missed_detection_passes >= MAX_MISSED_PASSES:
            tracked_faces = []
            seen_frame_counts.clear()
            current_recognition_status = {
                "faces_detected": [],
                "no_face": True,
                "too_dark": brightness < 60,
                "brightness": brightness,
                "last_update": current_time,
            }
          else:
            current_recognition_status["too_dark"] = brightness < 60
            current_recognition_status["brightness"] = brightness
            current_recognition_status["last_update"] = current_time
        else:
          missed_detection_passes = 0
          detected_list = []
          seen_known_this_frame = set()
          next_tracked = []
          just_logged_names = set()

          for (top, right, bottom, left), face_encoding in zip(
              face_locations, face_encodings
          ):
            top = int(round(top * INV_DETECT_SCALE))
            right = int(round(right * INV_DETECT_SCALE))
            bottom = int(round(bottom * INV_DETECT_SCALE))
            left = int(round(left * INV_DETECT_SCALE))

            name = "Unknown"
            confidence = 0.0
            color = (0, 0, 255)
            is_active_face = False

            if len(known_encodings_np) > 0:
              distances = np.linalg.norm(
                  known_encodings_np - face_encoding, axis=1
              )
              min_idx = int(np.argmin(distances))
              min_distance = float(distances[min_idx])

              if min_distance <= match_threshold:
                name = known_names[min_idx]
                confidence = max(0.0, (1.0 - min_distance) * 100.0)
                if confidence > 80:
                  color = (0, 255, 0)
                elif confidence > 65:
                  color = (50, 205, 50)
                else:
                  color = (0, 200, 200)

            detected_list.append({"name": name, "confidence": confidence})

            if name == "Unknown":
              is_active_face, _ = handle_unknown_face(
                  face_encoding=face_encoding,
                  clean_frame=clean_frame,
                  box=(top, right, bottom, left),
                  now_dt=current_time,
                  threshold=match_threshold,
                  confirm_needed=confirm_needed,
              )
            else:
              seen_known_this_frame.add(name)
              last_active_time[name] = current_time
              seen_frame_counts[name] = seen_frame_counts.get(name, 0) + 1

              if seen_frame_counts[name] >= confirm_needed:
                existing_entry = next(
                    (
                        item
                        for item in recognition_logs.get(today, [])
                        if item.get("name") == name
                    ),
                    None,
                )
                was_already_logged = existing_entry is not None
                get_or_create_person_note(name, confidence, current_time)
                active_people.add(name)
                if not was_already_logged:
                  just_logged_names.add(name)
              is_active_face = name in active_people

            next_tracked.append((
                top,
                right,
                bottom,
                left,
                name,
                confidence,
                color,
                is_active_face,
            ))

          for person_name in list(seen_frame_counts.keys()):
            if person_name not in seen_known_this_frame:
              seen_frame_counts[person_name] = 0

          tracked_faces = next_tracked
          current_recognition_status = {
              "faces_detected": detected_list,
              "no_face": False,
              "too_dark": brightness < 60,
              "brightness": brightness,
              "last_update": current_time,
          }
      else:
        for _, _, _, _, name, _, _, _ in tracked_faces:
          if name != "Unknown":
            last_active_time[name] = current_time

      mark_departed_people(current_time, grace_seconds=grace_seconds)

      # Top status bar
      cv2.rectangle(frame, (0, 0), (width, 76), (0, 0, 0), -1)
      cv2.putText(
          frame,
          f"Faces: {len(tracked_faces)} | Cam: {active_source}",
          (20, 28),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (255, 255, 255),
          2,
      )

      too_dark = bool(current_recognition_status.get("too_dark", False))
      if too_dark:
        cv2.putText(
            frame,
            "LOW LIGHT",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
        )
      elif not tracked_faces:
        cv2.putText(
            frame,
            "Scanning...",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 180, 180),
            2,
        )
      else:
        cv2.putText(
            frame,
            "Recognizing & Tracking Presence",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

      for (
          top,
          right,
          bottom,
          left,
          name,
          confidence,
          color,
          is_active_face,
      ) in tracked_faces:
        thickness = 3 if name != "Unknown" else 2
        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)

        still_active = (
            (name in active_people) if name != "Unknown" else is_active_face
        )
        status_tag = " [ACTIVE]" if still_active else ""
        label = (
            f"Unknown{status_tag}"
            if name == "Unknown"
            else f"{name} ({confidence:.0f}%){status_tag}"
        )

        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1
        )
        box_w = max(text_w + 12, right - left)
        cv2.rectangle(
            frame,
            (left, bottom - text_h - 18),
            (left + box_w, bottom),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (left + 6, bottom - 7),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

        if SETTINGS.get("enable_welcome_msg") and name in just_logged_names:
          banner = f"ACTIVE: {name.upper()}"
          (bw, _), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
          bx = max(20, (width - bw) // 2)
          by = 115
          cv2.rectangle(
              frame,
              (bx - 12, by - 38),
              (bx + bw + 12, by + 12),
              (0, 255, 0),
              -1,
          )
          cv2.putText(
              frame,
              banner,
              (bx, by),
              cv2.FONT_HERSHEY_DUPLEX,
              1.1,
              (0, 0, 0),
              2,
          )

      active_now = sum(
          1
          for item in recognition_logs.get(today, [])
          if item.get("status") == "active"
      )
      cv2.putText(
          frame,
          f"Active: {active_now} | Known: {total_known_people_count}",
          (max(10, width - 290), 28),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (0, 255, 0),
          2,
      )

      ret, buffer = cv2.imencode(".jpg", frame)
      if ret:
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )

  finally:
    mark_departed_people(datetime.now(), grace_seconds=0.0)
    if camera is not None and camera.isOpened():
      camera.release()
    camera = None


@app.route("/video-feed")
def video_feed():
  """MJPEG video streaming route."""
  return Response(
      generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
  )


@app.route("/api/recognition/start", methods=["POST"])
def start_recognition():
  """Start live face recognition."""
  global recognition_active
  recognition_active = True
  return jsonify({"success": True, "message": "Recognition started"})


@app.route("/api/recognition/stop", methods=["POST"])
def stop_recognition():
  """Pause live face recognition and mark active faces as left."""
  global recognition_active, current_recognition_status, seen_frame_counts
  recognition_active = False
  seen_frame_counts.clear()
  mark_departed_people(datetime.now(), grace_seconds=0.0)
  current_recognition_status = {
      "faces_detected": [],
      "no_face": False,
      "too_dark": False,
      "brightness": 0.0,
      "last_update": None,
  }
  return jsonify({"success": True, "message": "Recognition stopped"})


@app.route("/api/recognition/status")
def get_recognition_status():
  """Get current live recognition status."""
  if not recognition_active:
    return jsonify({"active": False})

  last_upd = current_recognition_status.get("last_update")
  return jsonify({
      "active": True,
      "faces_detected": current_recognition_status.get("faces_detected", []),
      "no_face": bool(current_recognition_status.get("no_face", False)),
      "too_dark": bool(current_recognition_status.get("too_dark", False)),
      "brightness": float(current_recognition_status.get("brightness", 0.0)),
      "last_update": last_upd.isoformat() if last_upd else None,
  })


@app.route("/api/logs")
def get_logs():
  """Get today's recognition notes."""
  today = str(date.today())
  entries = recognition_logs.get(today, [])
  return jsonify({
      "date": today,
      "count": len(entries),
      "logs": entries,
  })


@app.route("/api/logs/add", methods=["POST"])
def add_custom_note():
  """Add a manual note for a recognized or named person."""
  data = request.get_json(silent=True) or {}
  name = (data.get("name") or "").strip()
  note_text = (data.get("note") or "").strip()
  confidence = float(data.get("confidence", 100.0))

  if not name and not note_text:
    return jsonify({"error": "Name or note text is required"}), 400

  entry = add_custom_note_entry(
      name=name, note_text=note_text, confidence=confidence
  )
  return jsonify({"success": True, "entry": entry})


@app.route("/api/logs/clear", methods=["POST"])
def clear_today_logs():
  """Clear today's recognition notes and reset presence state."""
  today = str(date.today())
  recognition_logs[today] = []
  active_people.clear()
  seen_frame_counts.clear()
  last_active_time.clear()
  unknown_tracks.clear()
  save_logs()
  return jsonify({"success": True, "message": "Cleared today's logs"})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
  """Get or update recognition settings."""
  if request.method == "GET":
    return jsonify({"settings": SETTINGS})

  data = request.get_json(silent=True) or {}
  for key in SETTINGS:
    if key in data:
      if key == "camera_source":
        SETTINGS[key] = normalize_camera_source(data[key])
      else:
        SETTINGS[key] = data[key]

  return jsonify({"success": True, "settings": SETTINGS})


if __name__ == "__main__":
  load_logs()
  load_encodings()
  refresh_people_count()
  app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)