from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data/blood_cells/data.yaml",
    epochs=5,
    imgsz=640
)