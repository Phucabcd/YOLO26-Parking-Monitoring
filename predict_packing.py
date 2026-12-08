import json
import cv2
from ultralytics import YOLO

MODEL = "runs/detect/train/weights/best.pt"
VIDEO = "data/carPark.mp4"
OUTPUT = "parking_result.mp4"
CONF = 0.5               # xe that: 0.79-0.90, box nham nguoi/xe hang: ~0.34
MIN_BOX_SIZE = 35        # bo khung nho hon 35px: nguoi di bo / xe hang
MIN_OVERLAP_RATIO = 0.3  # khung xe phai che >= 30% o spot moi tinh co xe

with open("spots.json") as f:
    spots = json.load(f)  # moi o: [x, y, w, h]

model = YOLO(MODEL)
cap = cv2.VideoCapture(VIDEO)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
spot_state = [False] * len(spots)   # False = trong, True = co xe
empty_streak = [0] * len(spots)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, verbose=False, conf=CONF)
    raw_boxes = results[0].boxes.xyxy.tolist() if len(results[0].boxes) else []

    boxes = []
    for (x1, y1, x2, y2) in raw_boxes:
        if (x2 - x1) >= MIN_BOX_SIZE and (y2 - y1) >= MIN_BOX_SIZE:
            boxes.append((x1, y1, x2, y2))

    free = 0
    for i, (sx, sy, sw, sh) in enumerate(spots):
        raw_occupied = False
        for (x1, y1, x2, y2) in boxes:
            ox = max(0, min(sx + sw, x2) - max(sx, x1))
            oy = max(0, min(sy + sh, y2) - max(sy, y1))
            if ox * oy >= MIN_OVERLAP_RATIO * sw * sh:
                raw_occupied = True
                break
        if raw_occupied:
            spot_state[i] = True
            empty_streak[i] = 0
        else:
            empty_streak[i] += 1
            if empty_streak[i] >= 24:
                spot_state[i] = False
        occupied = spot_state[i]
        color = (0, 0, 255) if occupied else (0, 255, 0)
        if not occupied:
            free += 1
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), color, 2)

    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 1)

    cv2.putText(frame, f"Free: {free}/{len(spots)}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    out.write(frame)

cap.release()
out.release()
print(f"Done, video result: {OUTPUT}")