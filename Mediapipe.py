import os
import mediapipe as mp

from OpenCV import Camera_access

file_name = 'pose_landmarker_lite.task'
absolute_path = os.path.abspath(file_name)

class Pose_Estimation:
    #ALL ATTRIBUTES/METHODS#
    def __init__(self):
        self.BaseOptions = mp.tasks.BaseOptions
        self.PoseLandmarker = mp.tasks.vision.PoseLandmarker
        self.PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode.LIVE_STREAM
        self.latest_result = None

    #FUNCTION THAT CALLS RESULTS#

    def call_back_func(self, result: mp.tasks.vision.PoseLandmarkerResult,output_image: mp.Image, timestamp_ms: int):
        print(f'Pose Landmark Result{result}')
        self.latest_result = result

    def get_last_result(self):
        return self.latest_result

    def Mediapipe(self,call_back):
        options = self.PoseLandmarkerOptions(
            base_options = self.BaseOptions(model_asset_path = absolute_path),
            running_mode = self.VisionRunningMode,
            output_segmentation_masks = True,
            result_callback = call_back
        )
        detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)

        with self.PoseLandmarker.create_from_options(options) as landmarker:
            Cam = Camera_access()
            Cam.camera(landmarker,mp.tasks.vision.PoseLandmarkerResult)

if __name__ == '__main__':
    Pose = Pose_Estimation()
    Pose.Mediapipe(Pose.call_back_func)