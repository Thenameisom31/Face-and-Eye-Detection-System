
import cv2
import time


def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return gray


def detect_faces(gray_frame, face_cascade):
    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return faces


def detect_eyes(face_roi_gray, eye_cascade):
    eyes = eye_cascade.detectMultiScale(
        face_roi_gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(20, 20),
    )
    return eyes


def draw_detections(frame, faces, eyes_per_face):
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if i < len(eyes_per_face):
            face_x, face_y, eyes = eyes_per_face[i]
            for (ex, ey, ew, eh) in eyes:
                eye_x1 = face_x + ex
                eye_y1 = face_y + ey
                eye_x2 = face_x + ex + ew
                eye_y2 = face_y + ey + eh
                cv2.rectangle(frame, (eye_x1, eye_y1), (eye_x2, eye_y2), (255, 0, 0), 2)


def display_fps(frame, fps):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )


def get_eye_state(eyes_per_face, num_faces):
    if num_faces == 0:
        return "none"
    total_eyes = sum(len(eyes) for _, _, eyes in eyes_per_face)
    return "open" if total_eyes >= 1 else "closed"


def display_eye_state(frame, eye_state):
    if eye_state == "none":
        text = "No face detected"
        color = (128, 128, 128)
    elif eye_state == "open":
        text = "Eyes open"
        color = (0, 255, 0)
    else:
        text = "Eyes closed"
        color = (0, 0, 255)

    w = frame.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = w - text_w - 20
    y = 35

    cv2.putText(frame, text, (x, y), font, font_scale, (0, 0, 0), thickness + 1)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"

    face_cascade = cv2.CascadeClassifier()
    eye_cascade = cv2.CascadeClassifier()

    if not face_cascade.load(face_cascade_path):
        print(f"Error: Could not load face cascade from {face_cascade_path}")
        return

    if not eye_cascade.load(eye_cascade_path):
        print(f"Error: Could not load eye cascade from {eye_cascade_path}")
        return

    prev_time = time.perf_counter()
    window_name = "Face & Eye Detection - Press Q to quit"

    print("Starting face and eye detection. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Error: No frame captured.")
            break

        gray = preprocess_frame(frame)
        faces = detect_faces(gray, face_cascade)

        eyes_per_face = []
        for (x, y, w, h) in faces:
            face_roi = gray[y : y + h, x : x + w]
            eyes = detect_eyes(face_roi, eye_cascade)
            eyes_per_face.append((x, y, eyes))

        draw_detections(frame, faces, eyes_per_face)

        eye_state = get_eye_state(eyes_per_face, len(faces))
        display_eye_state(frame, eye_state)

        current_time = time.perf_counter()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        display_fps(frame, fps)

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")


if __name__ == "__main__":
    main()
