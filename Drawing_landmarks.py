from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import Mediapipe
from mediapipe.tasks.python.components.containers import NormalizedLandmark
import numpy as np


class Drawing_landmarks:

    def draw_landmarks_on_image(self, image, detection_result):
        pose_landmarkings = detection_result.pose_landmarks
        video = np.copy(image)

        for x in range(len(pose_landmarkings)):
            pose_landmarks = pose_landmarkings[x]

            pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            pose_landmarks_proto.landmark.extend([landmark_pb2.NormalizedLandmark(
                x=landmark.x,
                y=landmark.y,
                z=landmark.z) for landmark in pose_landmarks
            ])
            solutions.drawing_utils.draw_landmarks(
                video,
                pose_landmarks_proto,
                solutions.pose.POSE_CONNECTIONS,
                solutions.drawing_styles.get_default_pose_landmarks_style())
        return video
