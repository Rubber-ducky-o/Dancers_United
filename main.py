import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import os
import time
import numpy as np

path_model = 'pose_landmarker_lite.task'
pose_model = os.path.join(os.getcwd(), path_model)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
MARGIN = 10
FONT_SIZE = 1
THICKNESS = 1
COLOR_TEXT = (88,205,54)

def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    print('pose landmarker result: {}'.format(result))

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
        convert_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        framing_rgb = mp.Image(image_format = mp.ImageFormat.SRGB, data = convert_rgb)
        frame = framing_rgb.numpy_view()

        timestamp = int(time.time() * 1000)


        landmarker.detect_async(framing_rgb, timestamp)
        cv2.imshow('Dance_project',frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
