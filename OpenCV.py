import cv2
import time
import Drawing_landmarks
import numpy as np
import mediapipe as mp
from abc import ABC, abstractmethod

class Camera_access:

    @staticmethod
    def FPS_results(video_output, prev_time):
        next_frame = time.time()
        font = cv2.FONT_HERSHEY_SIMPLEX
        next_frame = time.time()
        fps = 1 / (next_frame - prev_time)
        fps = f'FPS: {str(int(fps))}'
        cv2.putText(video_output, fps, (7, 70), font, 1, (100, 255, 0), 1, cv2.LINE_AA)
        return next_frame

    @staticmethod
    def camera(landmarker = None,returned_callback = None):
        cap = cv2.VideoCapture(0)
        prev_time = time.time()
        if not cap.isOpened():
            print('Could not open Webcam')
            exit()

        while True:
            ret, frame = cap.read()

            if not ret:
                print('Could not read frame')
                break
            Timing = int(time.time() * 1000)

            video_output = frame
            RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            RGB_FRAME = mp.Image(image_format= mp.ImageFormat.SRGB, data = RGB)
            annotated_image = video_output

            if landmarker is not None:
                landmarker.detect_async(RGB_FRAME, Timing)
                resulted_points = returned_callback()
                try:
                    annotated_image = Drawing_landmarks.Drawing_landmarks.draw_landmarks_on_image(
                        frame, resulted_points)
                except Exception as e:
                    print(f'Error at {e}')

            prev_time = Camera_access.FPS_results(annotated_image,prev_time)

            cv2.imshow('ANNOTATED',annotated_image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    Camera_access.camera()