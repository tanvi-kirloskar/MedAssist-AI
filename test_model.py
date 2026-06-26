from ultralytics import YOLO

# Load trained model
model = YOLO("models/blood_cell/blood_cell_detector.pt")

# Test image
results = model.predict(
    source="data/blood_cells/images/val/BloodImage_00000.jpg",
    save=True,
    conf=0.25
)

print("Prediction Complete!")