import cv2
import json

IMAGE_PATH = "frames/frame_001.jpg"
OUTPUT_PATH = "spots.json"
SIZE = 45  # ô vuông 45x45, khoảng 40% ô đậu

spots = []
img = cv2.imread(IMAGE_PATH)
clone = img.copy()

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        x1 = x - SIZE // 2
        y1 = y - SIZE // 2
        spots.append([x1, y1, SIZE, SIZE])
        cv2.rectangle(clone, (x1, y1), (x1 + SIZE, y1 + SIZE), (0, 255, 0), 2)
        cv2.imshow("make_spots", clone)
        print(f"Done, saved spot {len(spots)}: {[x1, y1, SIZE, SIZE]}")

cv2.imshow("make_spots", clone)
cv2.setMouseCallback("make_spots", click)

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord("u") and spots:  # undo ô cuối
        spots.pop()
        clone = img.copy()
        for (x1, y1, w, h) in spots:
            cv2.rectangle(clone, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 2)
        cv2.imshow("make_spots", clone)
    elif key == ord("s"):
        with open(OUTPUT_PATH, "w") as f:
            json.dump(spots, f)
        print(f"Done, saved {len(spots)} spots to {OUTPUT_PATH}")
        break
    elif key == ord("q"):
        break

cv2.destroyAllWindows()