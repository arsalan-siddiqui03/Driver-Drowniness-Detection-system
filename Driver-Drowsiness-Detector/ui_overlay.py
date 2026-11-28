import cv2
import numpy as np
from datetime import datetime
import time

class UIOverlay:
    def __init__(self):
        pass

    def draw_landmarks(self, frame, data):
        if not data["face_detected"]:
            return frame

        if data["face_bbox"]:
            x1, y1, x2, y2 = data["face_bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for pt in data["left_eye_coords"]:
            cv2.circle(frame, pt, 2, (0, 255, 255), -1)
        for pt in data["right_eye_coords"]:
            cv2.circle(frame, pt, 2, (0, 255, 255), -1)
        for pt in data["mouth_coords"]:
            cv2.circle(frame, pt, 2, (255, 255, 0), -1)

        return frame

    def draw_datetime(self, frame):
        now = datetime.now()
        dt_str = now.strftime("%d-%m-%Y  %H:%M")
        h, w, _ = frame.shape
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.65
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(dt_str, font, scale, thickness)
        
        x = w - text_w - 20
        y = 35
        cv2.rectangle(frame, (x - 8, y - text_h - 8), (x + text_w + 8, y + 8), (0, 0, 0), -1)
        cv2.putText(frame, dt_str, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return frame

    def draw_progress_bar(self, frame, percentage):
        bar_x, bar_y = 20, 25
        bar_w, bar_h = 220, 28

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)

        fill_w = int((percentage / 100.0) * (bar_w - 4))
        color = (0, 255, 0)
        if percentage == 50:
            color = (0, 215, 255)
        elif percentage >= 75:
            color = (0, 100, 255)

        if fill_w > 0:
            cv2.rectangle(frame, (bar_x + 2, bar_y + 2), (bar_x + 2 + fill_w, bar_y + bar_h - 2), color, -1)

        label = f"Drowsiness: {percentage}%"
        cv2.putText(frame, label, (bar_x, bar_y + bar_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    def draw_alert_overlay(self, frame, msg="Dont sleep, Splash water on face or properly take a nap"):
        h, w, _ = frame.shape
        blink = int(time.time() * 4) % 2 == 0

        if blink:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.72
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(msg, font, scale, thickness)

        if text_w > w - 40:
            scale = 0.55
            (text_w, text_h), _ = cv2.getTextSize(msg, font, scale, thickness)

        cx = (w - text_w) // 2
        cy = h // 2

        pad = 16
        cv2.rectangle(frame, (cx - pad, cy - text_h - pad), (cx + text_w + pad, cy + pad), (0, 0, 180), -1)
        cv2.rectangle(frame, (cx - pad, cy - text_h - pad), (cx + text_w + pad, cy + pad), (255, 255, 255), 2)
        cv2.putText(frame, msg, (cx, cy), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return frame
