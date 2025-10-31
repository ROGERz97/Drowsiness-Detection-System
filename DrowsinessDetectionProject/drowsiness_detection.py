import cv2
import dlib
import time
from scipy.spatial import distance as dist
from imutils import face_utils
from playsound import playsound
import threading

# Thresholds and consecutive frame length for triggering the alert
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 48  # Tune based on your webcam FPS

def sound_alarm(path):
    # Plays an alarm sound from the given file path
    playsound(path)

def eye_aspect_ratio(eye):
    # Computes the eye aspect ratio
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def check_drowsiness(ear, frame):
    global counter, alarm_on
    if ear < EYE_AR_THRESH:
        counter += 1
        if counter >= EYE_AR_CONSEC_FRAMES:
            if not alarm_on:
                alarm_on = True
                # Play alarm sound in separate thread
                t = threading.Thread(target=sound_alarm, args=('clock-alarm-8761.mp3',))
                t.daemon = True
                t.start()
            cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        counter = 0
        alarm_on = False
    return frame

# Initialize global variables
counter = 0
alarm_on = False

# Load dlib face detector and facial landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')

# Get the indexes of the facial landmarks for the left and right eye
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# Start the video stream
cap = cv2.VideoCapture(0)
time.sleep(1.0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Visualize eyes on the frame
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Check for drowsiness and update frame
        frame = check_drowsiness(ear, frame)

        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
