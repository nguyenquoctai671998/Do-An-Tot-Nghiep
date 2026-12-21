# from ultralytics import YOLO

# # Tải mô hình YOLOv8n
# model = YOLO('best.pt')

# # Xuất sang định dạng ONNX
# model.export(format='onnx')


#export macbook
from ultralytics import YOLO

model = YOLO("yolo26n-m.pt")  # hoặc yolo11s.pt, yolov8s.pt
model.export(format="coreml", quantize=16, imgsz=640)
