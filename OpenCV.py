import cv2
import time
import numpy as np

class Camera_access:
    def camera(self,landmarker):
        cap = cv2.VideoCapture(0)
        prev_frame = 0

        if not cap.isOpened():
            print('Could not open Webcam')
            exit()

        while True:
            ret, frame = cap.read()

            if not ret:
                print('Could not read frame')
                break

            #COLOR CHANGING#
            video_output = frame
            RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Inverted = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            #FONTING OF FPS#
            font = cv2.FONT_HERSHEY_SIMPLEX
            next_frame = time.time()

            #FRAME NUMBER#
            fps = 1/(next_frame - prev_frame)
            fps = f'FPS: {str(int(fps))}'
            prev_frame = next_frame

            #TEXT AND VIDEO#
            cv2.putText(video_output, fps,(7,70), font, 1, (100,255,0),1,cv2.LINE_AA)
            cv2.imshow('Video',video_output)
            #cv2.imshow('Inverted',Inverted)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    Cam = Camera_access()
    Cam.camera()