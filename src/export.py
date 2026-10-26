import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from ultralytics import YOLO

if __name__ == '__main__':
    model_path = 'runs/detect/sidewalks4all/weights/best.pt'
    
    if os.path.exists(model_path):
        model = YOLO(model_path)
        model.export(format='onnx')
        print(f"Model exported to ONNX format from {model_path}")
    else:
        print(f"Model not found at {model_path}. Please train the model first.")
