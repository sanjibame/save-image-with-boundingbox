from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Loads standard pretrained nano AI model
results = model("input.jpg")  # Automatically runs AI inference on your image

for result in results:
    result.save(filename="output.jpg")  # Saves image with drawn bounding boxes
