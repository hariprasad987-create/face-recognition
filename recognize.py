"""
Real-time Face Recognition Script

This script loads pre-computed face encodings and performs real-time face recognition
using a webcam feed. It detects faces, matches them against known faces, and displays
the results with bounding boxes and names.

Usage:
    python recognize.py

Controls:
- Press 'q' to quit
- Press 's' to save current frame
- Press 'c' to clear the console output
- Press 'h' to toggle help display

Requirements:
- Run encode_faces.py first to generate the encodings file
- Webcam/camera connected and accessible
"""

import cv2
import sys
import time
from utils import (
    load_encodings_from_file,
    draw_bounding_box,
    preprocess_frame,
    get_video_properties,
    create_status_display_text,
    save_frame
)

try:
    import face_recognition
    print("✓ face_recognition library loaded successfully")
except ImportError as e:
    print(f"Error: Could not import face_recognition: {e}")
    print("Please install the required packages: pip install -r requirements.txt")
    sys.exit(1)


def initialize_camera(camera_index=0, width=640, height=480):
    """
    Initialize the camera/webcam at a lower resolution for smoother FPS.
    """
    print("Initializing camera...")
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        print("Make sure your webcam is connected and not being used by another application.")
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    cam_width, cam_height, fps = get_video_properties(cap)
    print(f"Camera initialized: {cam_width}x{cam_height} @ {fps} FPS")

    return cap


def detect_and_match_faces(frame, known_encodings, known_names, tolerance=0.6, scale_factor=0.25):
    """
    Detect and match faces on a downscaled frame, returning boxes scaled back to original size.

    Returns:
        list[tuple]: Each item is (top, right, bottom, left, label, confidence_or_None)
    """
    small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
    rgb_small_frame = preprocess_frame(small_frame)

    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
    if not face_locations:
        return []

    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    inv_scale = 1.0 / scale_factor
    results = []

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        distances = face_recognition.face_distance(known_encodings, face_encoding)

        label = "Unknown"
        confidence = None

        if len(distances) > 0:
            min_distance_idx = distances.argmin()
            min_distance = distances[min_distance_idx]

            if min_distance <= tolerance:
                label = known_names[min_distance_idx]
                confidence = 1.0 - min_distance

        top_full = int(top * inv_scale)
        right_full = int(right * inv_scale)
        bottom_full = int(bottom * inv_scale)
        left_full = int(left * inv_scale)

        results.append((top_full, right_full, bottom_full, left_full, label, confidence))

    return results


def draw_results(frame, detections, show_confidence=True):
    """
    Draw bounding boxes on the full-resolution frame from cached or fresh detections.
    """
    num_detected = len(detections)
    num_recognized = 0

    for top, right, bottom, left, label, confidence in detections:
        if confidence is not None:
            num_recognized += 1
            if show_confidence:
                draw_bounding_box(frame, top, right, bottom, left, label, confidence)
            else:
                draw_bounding_box(frame, top, right, bottom, left, label)
        else:
            draw_bounding_box(frame, top, right, bottom, left, label)

    return frame, num_detected, num_recognized


def display_status_info(frame, status_text, position=(10, 30)):
    """
    Display status information on the frame.
    """
    lines = status_text.split('\n')

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    line_height = 30

    for i, line in enumerate(lines):
        y_position = position[1] + (i * line_height)
        cv2.putText(frame, line, (position[0] + 2, y_position + 2),
                    font, font_scale, (0, 0, 0), font_thickness)
        cv2.putText(frame, line, (position[0], y_position),
                    font, font_scale, (255, 255, 255), font_thickness)


def main():
    """
    Main function to run the real-time face recognition system.
    """
    print("Real-time Face Recognition System")
    print("=" * 40)

    print("Loading face encodings...")
    known_encodings, known_names = load_encodings_from_file()

    if not known_encodings:
        print("No face encodings found. Please run encode_faces.py first.")
        return

    cap = initialize_camera(camera_index=0, width=640, height=480)
    if cap is None:
        return

    print("\nStarting real-time recognition...")
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  'c' - Clear console")
    print("  'h' - Toggle help display")

    tolerance = 0.6
    show_confidence = True
    show_help = False

    # Speed tuning knobs
    scale_factor = 0.25   # 0.5 gives higher accuracy at higher CPU cost; 0.25 is fastest
    frame_skip = 2        # Run detection/encoding every 2nd frame

    last_detections = []
    loop_count = 0
    frame_count = 0
    start_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break

            if loop_count % frame_skip == 0:
                last_detections = detect_and_match_faces(
                    frame,
                    known_encodings,
                    known_names,
                    tolerance=tolerance,
                    scale_factor=scale_factor
                )

            processed_frame, num_detected, num_recognized = draw_results(
                frame,
                last_detections,
                show_confidence=show_confidence
            )

            loop_count += 1
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time > 0:
                fps = frame_count / elapsed_time

            status_text = create_status_display_text(num_detected, num_recognized, fps)
            display_status_info(processed_frame, status_text)

            if show_help:
                help_text = "q: quit | s: save | c: clear | h: help"
                cv2.putText(processed_frame, help_text, (10, processed_frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Face Recognition', processed_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"captured_frame_{timestamp}.jpg"
                save_frame(frame, filename)
            elif key == ord('c'):
                print("\033c", end="")
            elif key == ord('h'):
                show_help = not show_help
                print(f"Help display: {'ON' if show_help else 'OFF'}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed.")


if __name__ == "__main__":
    main()