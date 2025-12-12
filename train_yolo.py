from ultralytics import YOLO
import torch

def train_detector():
    if torch.cuda.is_available():
        print(f"GPU is available: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU not available, training will be on CPU (this will be slow).")
        return

    # Load a pre-trained YOLOv8 model.
    model = YOLO('yolov8n.pt') 

    # Path to dataset configuration YAML file
    data_yaml_path = r'C:\Users\harsh\Downloads\phase2\processed_data\lp_dataset.yaml'

    print("Starting YOLOv8 training...")
    # Train the model
    results = model.train(
        data=data_yaml_path,
        epochs=200,
        imgsz=640,
        batch=8,
        name='yolov8_lp_detector'
    )

    print("\nYOLOv8 training complete.")
    print("Your trained model is saved as 'best.pt' in the 'runs/detect/yolov8_lp_detector' directory.")

if __name__ == '__main__':
    train_detector()
