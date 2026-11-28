import cv2
import time
import os
import pygame
from detector import DrowsinessDetector
from ui_overlay import UIOverlay

def main():
    pygame.mixer.init()
    siren_path = os.path.join("assets", "siren.mp3")
    siren_sound = None
    if os.path.exists(siren_path):
        siren_sound = pygame.mixer.Sound(siren_path)

    cap = cv2.VideoCapture(0)
    detector = DrowsinessDetector()
    ui = UIOverlay()

    eye_close_start = None
    eye_close_counted = False
    eye_close_count = 0

    yawn_start = None
    yawn_counted = False
    yawn_count = 0

    head_turn_start = None

    alert_active = False
    alert_start_time = 0.0
    alert_msg = ""
    ALERT_DURATION = 5.0

    DROWSY_MSG = "Dont sleep, Splash water on face or properly take a nap"
    FOCUS_MSG = "Focus on front"

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        current_time = time.time()

        data = detector.process_frame(frame)
        frame = ui.draw_landmarks(frame, data)

        if alert_active:
            if current_time - alert_start_time >= ALERT_DURATION:
                alert_active = False
                eye_close_count = 0
                yawn_count = 0
                head_turn_start = None
                if siren_sound:
                    siren_sound.stop()
        else:
            if data["face_detected"]:
                # Eye closure logic
                if data["eyes_closed"]:
                    if eye_close_start is None:
                        eye_close_start = current_time
                        eye_close_counted = False
                    else:
                        elapsed_eye = current_time - eye_close_start
                        required_duration = 1.0 if eye_close_count >= 2 else 2.0

                        if elapsed_eye >= required_duration and not eye_close_counted:
                            eye_close_count += 1
                            eye_close_counted = True
                            if eye_close_count >= 3:
                                alert_active = True
                                alert_start_time = current_time
                                alert_msg = DROWSY_MSG
                                if siren_sound:
                                    siren_sound.play(loops=-1)
                else:
                    eye_close_start = None
                    eye_close_counted = False

               
                if not alert_active:
                    if data["yawning"]:
                        if yawn_start is None:
                            yawn_start = current_time
                            yawn_counted = False
                        else:
                            elapsed_yawn = current_time - yawn_start
                            if elapsed_yawn >= 1.5 and not yawn_counted:
                                yawn_count += 1
                                yawn_counted = True
                                if yawn_count >= 2:
                                    alert_active = True
                                    alert_start_time = current_time
                                    alert_msg = DROWSY_MSG
                                    if siren_sound:
                                        siren_sound.play(loops=-1)
                    else:
                        yawn_start = None
                        yawn_counted = False

                # Head turn (distraction) logic
                if not alert_active:
                    if data["head_turned"]:
                        if head_turn_start is None:
                            head_turn_start = current_time
                        elif current_time - head_turn_start >= 3.0:
                            alert_active = True
                            alert_start_time = current_time
                            alert_msg = FOCUS_MSG
                            if siren_sound:
                                siren_sound.play(loops=-1)
                    else:
                        head_turn_start = None
            else:
                eye_close_start = None
                eye_close_counted = False
                yawn_start = None
                yawn_counted = False
                head_turn_start = None

        # Progress percentage calculation
        eye_pct = 50 if eye_close_count == 1 else (75 if eye_close_count == 2 else 0)
        yawn_pct = 50 if yawn_count == 1 else 0
        progress_pct = 100 if alert_active else max(eye_pct, yawn_pct)

        frame = ui.draw_progress_bar(frame, progress_pct)
        frame = ui.draw_datetime(frame)

        if alert_active:
            frame = ui.draw_alert_overlay(frame, alert_msg)

        cv2.imshow("Driver Drowsiness Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if siren_sound:
        siren_sound.stop()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
