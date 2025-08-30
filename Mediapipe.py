import os
import mediapipe as mp
from mediapipe.python.solutions.pose import PoseLandmark
from mediapipe.framework.formats import landmark_pb2
from Drawing_landmarks import Drawing_landmarks

import OpenCV
from OpenCV import Camera_access

file_name = 'pose_landmarker_lite.task'
absolute_path = os.path.abspath(file_name)

class Pose_Estimation:
    def __init__(self):
        self.BaseOptions = mp.tasks.BaseOptions
        self.PoseLandmarker = mp.tasks.vision.PoseLandmarker
        self.PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode

    def call_back(self, result: mp.tasks.vision.PoseLandmarkerResult):
        print(f'Pose Landmark Result{result}')

    def Mediapipe(self):

        options = self.PoseLandmarkerOptions(
            base_options = self.BaseOptions(model_asset_path = absolute_path),
            running_mode = self.VisionRunningMode.LIVE_STREAM,
            output_segmentation_masks = True
        )
        detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        detection_result = detector.detect(
        )
        drawing_video = Drawing_landmarks.draw_landmarks_on_image(

        )
        with self.PoseLandmarker.create_from_options(options) as landmarker:
            Cam = Camera_access()
            Cam.camera(landmarker)

if __name__ == '__main__':
    Pose = Pose_Estimation()
    Pose.Mediapipe()