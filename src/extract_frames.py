import cv2
import os

VIDEO_PATH = "data/carPark.mp4"
OUTPUT_DIR = "frames"
SECONDS_PER_FRAME = 1  # cứ 1 giây lấy 1 frame

os.makedirs(OUTPUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)          # video này: 24 fps
step = int(fps * SECONDS_PER_FRAME)      # cứ 24 frame thì lấy 1 frame

frame_index = 0
saved = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_index % step == 0:
        saved += 1
        cv2.imwrite(f"{OUTPUT_DIR}/frame_{saved:03d}.jpg", frame)
    frame_index += 1

cap.release()
print(f"Done, saved {saved} frames to {OUTPUT_DIR}/")