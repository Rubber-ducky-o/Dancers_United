import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
import cv2
import os
import time
import numpy as np

path_model = 'pose_landmarker_lite.task'
pose_model = os.path.join(os.getcwd(), path_model)

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
latest_landmarks = None
latest_timestamp = -1


def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_landmarks, latest_timestamp
    print('pose landmarker result: {}'.format(result))
    if result.pose_landmarks and (len(result.pose_landmarks) != 0):
        latest_landmarks = result.pose_landmarks
        latest_timestamp = timestamp_ms

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path= pose_model),
    running_mode = VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

with PoseLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print('Could not open webcam')
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Could not read frame')
            break
        frame_np = np.array(frame)
        convert_rgb = cv2.cvtColor(frame_np, cv2.COLOR_BGR2RGB)
        framing_rgb = mp.Image(image_format = mp.ImageFormat.SRGB, data = convert_rgb)

        timestamp = int(time.time() * 1000)

        #drawing_the_marks

        landmarker.detect_async(framing_rgb, timestamp)
        if latest_landmarks is not None:
            for pose_landmark in latest_landmarks:
                probuf = []
                for l in pose_landmark:
                    proto = landmark_pb2.NormalizedLandmark()
                    proto.x = l.x
                    proto.y = l.y
                    proto.z = l.z
                    proto.visibility = getattr(l, 'visibility', 0.0)
                    proto.presence = getattr(l, 'presence', 0.0)
                    probuf.append(proto)
                proto_lst = landmark_pb2.NormalizedLandmarkList(landmark = probuf)


                mp_drawing.draw_landmarks(
                    frame,
                    proto_lst,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(
                        color=(57, 255, 20), thickness = 2, circle_radius =2
                    ),
                    mp_drawing.DrawingSpec(color= (27,3,163), thickness = 2, circle_radius = 2
                )
                )


        cv2.imshow('Dance_project',frame)


        latest_landmarks = None

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
