import cv2
import time
import Drawing_landmarks
import numpy as np
import mediapipe as mp

class Camera_access:
    @staticmethod
    def camera(landmarker,returned_callback):
        cap = cv2.VideoCapture(0)
        prev_frame = 0
        next_frame = 0
        if not cap.isOpened():
            print('Could not open Webcam')
            exit()

        while True:
            ret, frame = cap.read()

            if not ret:
                print('Could not read frame')
                break
            #TIMESTAMP#
            Timing = int(time.time() * 1000)

            #COLOR CHANGING#
            video_output = frame
            RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Inverted = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            #DIMENSIONS#
            image_height,image_width = 480,640

            #FONTING OF FPS#
            font = cv2.FONT_HERSHEY_SIMPLEX
            next_frame = time.time()

            #FRAME NUMBER#
            fps = 1/(next_frame - prev_frame)
            prev_frame = next_frame
            fps = str(int(fps))
            '''CAMERA NUMERO 1'''
            cv2.putText(video_output, fps, (7, 70), font, 1, (100, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow('Video', video_output)

            '''CAMERA NUMERO 2'''
            '''
            #Detect per frame#
            print('DETECT PER FRAME')
            RGB_RESIZE= np.zeros((image_height, image_width,3),dtype = np.uint8)
            print('RESIZED RGB')
            RGB_FRAME = mp.Image(image_format= mp.ImageFormat.SRGB, data = RGB_RESIZE)
            print('RGB FRAME RESIZED TO MP.IMAGE')
            detecting_result = landmarker.detect_async(RGB_FRAME, Timing)
            print('DETECTING_RESULT')


            try:
                annotated_image = Drawing_landmarks.Drawing_landmarks.draw_landmarks_on_image(
                    detecting_result.numpy_view(), returned_callback)

            #TEXT AND VIDEO#
                print('TEXT AND VIDEO')
                cv2.imshow('ANNOTATED',annotated_image)
            except Exception as e:
                print(f'Error at {e}')
            '''
            #QUIT OPTION#
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

