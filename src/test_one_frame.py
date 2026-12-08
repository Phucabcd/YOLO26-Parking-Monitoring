from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(
    source="frames/frame_001.jpg",
    imgsz=640,
    device="mps",
    save=True,
    project="runs/detect",
    name="predict_frame1",
)

print(f"Done, number of cars detected: {len(results[0].boxes)}")
print("Result image: runs/detect/predict_frame1/frame_001.jpg")