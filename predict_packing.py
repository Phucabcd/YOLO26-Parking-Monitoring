import json
import os  
import cv2
from ultralytics import YOLO
from fiftyone.utils.huggingface import load_from_hub

MODEL = "runs/detect/train/weights/best.pt"
# VIDEO = "data/carPark.mp4"  
IMG_DIR = "parking_rois_gopro/images"
ANNOTATIONS = "parking_rois_gopro/annotations.json"
OUTPUT = "parking_result_2.mp4"  
CONF = 0.5
MIN_BOX_SIZE = 35
MIN_OVERLAP_RATIO = 0.3

# with open("spots.json") as f:
#     spots = json.load(f)

model = YOLO(MODEL)


with open(ANNOTATIONS) as f:
    data = json.load(f)["test"]

OUT_W, OUT_H, OUT_FPS = 1280, 720, 24
out = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"),
                      OUT_FPS, (OUT_W, OUT_H))

total = correct = fp = fn = tested = 0

for file_name, rois, occupancy in zip(
        data["file_names"], data["rois_list"], data["occupancy_list"]):
    img_path = os.path.join(IMG_DIR, file_name)
    if not os.path.exists(img_path):
        continue
    frame = cv2.imread(img_path)
    h, w = frame.shape[:2]

    results = model.predict(frame, verbose=False, conf=CONF)
    raw_boxes = results[0].boxes.xyxy.tolist() if len(results[0].boxes) else []
    boxes = [(x1, y1, x2, y2) for (x1, y1, x2, y2) in raw_boxes
             if (x2 - x1) >= MIN_BOX_SIZE and (y2 - y1) >= MIN_BOX_SIZE]

    img_total = img_correct = 0  

    for roi, true_occupied in zip(rois, occupancy):
        xs = [p[0] * w for p in roi]
        ys = [p[1] * h for p in roi]
        sx, sy = min(xs), min(ys)
        sw, sh = max(xs) - sx, max(ys) - sy

        pred_occupied = False
        for (x1, y1, x2, y2) in boxes:
            ox = max(0, min(sx + sw, x2) - max(sx, x1))
            oy = max(0, min(sy + sh, y2) - max(sy, y1))
            if ox * oy >= MIN_OVERLAP_RATIO * sw * sh:
                pred_occupied = True
                break

        total += 1
        img_total += 1
        if pred_occupied == bool(true_occupied):
            correct += 1
            img_correct += 1
        elif pred_occupied:
            fp += 1
        else:
            fn += 1

        # ve o do/xanh theo du doan, o sai ve mau vang cho de thay
        if pred_occupied != bool(true_occupied):
            color = (0, 255, 255)      # vang = doan sai
        elif pred_occupied:
            color = (0, 0, 255)        # do = co xe
        else:
            color = (0, 255, 0)        # xanh = trong
        cv2.rectangle(frame, (int(sx), int(sy)),
                      (int(sx + sw), int(sy + sh)), color, 3)

    # ve khung xe model detect duoc
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

    # ghi ten anh va ti le dung len goc tren
    cv2.putText(frame, f"{file_name}  correct {img_correct}/{img_total}",
                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    # resize ve 1280x720 va ghi 24 frame cho 1 anh
    frame_out = cv2.resize(frame, (OUT_W, OUT_H))
    for _ in range(OUT_FPS):
        out.write(frame_out)

    tested += 1
    print(f"{file_name}: {len(boxes)} cars, correct {img_correct}/{img_total}")

out.release()  

print(f"\nImages tested: {tested}")
print(f"Total spots: {total}")
print(f"Occupancy accuracy: {correct / total:.4f}")
print(f"False positive: {fp}, False negative: {fn}")
print(f"Video result: {OUTPUT}")