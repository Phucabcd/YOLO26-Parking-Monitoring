from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(data="dataset/data.yaml", epochs=100, imgsz=640, device="mps")

print("Done, training completed")