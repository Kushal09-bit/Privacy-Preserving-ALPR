import os
import cv2
import numpy as np
import shutil
from sklearn.model_selection import train_test_split
import pandas as pd

def convert_corners_to_yolo(corners, img_width, img_height):
    """Converts 4 corner points to YOLO's [x_center, y_center, width, height] format."""
    x_coords = [p[0] for p in corners]
    y_coords = [p[1] for p in corners]

    x_min, y_min = min(x_coords), min(y_coords)
    x_max, y_max = max(x_coords), max(y_coords)

    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    width = x_max - x_min
    height = y_max - y_min

    # Normalize all values by image dimensions
    x_center /= img_width
    y_center /= img_height
    width /= img_width
    height /= img_height

    return x_center, y_center, width, height

def process_dataset(source_dir, output_base_dir):
    """
    This function is designed for your specific dataset structure where images and
    .txt labels are in the same folder.
    """
    print(f"Reading data from: {source_dir}")

    # Define all output paths
    centralized_dir = os.path.join(output_base_dir, 'centralized_dataset')
    ocr_dir = os.path.join(output_base_dir, 'ocr_dataset')

    # Start fresh by deleting old processed data
    for path in [centralized_dir, ocr_dir]:
        if os.path.exists(path):
            shutil.rmtree(path)
    
    # Create directories for centralized training (YOLO)
    central_images_train = os.path.join(centralized_dir, 'images', 'train')
    central_labels_train = os.path.join(centralized_dir, 'labels', 'train')
    central_images_val = os.path.join(centralized_dir, 'images', 'val')
    central_labels_val = os.path.join(centralized_dir, 'labels', 'val')
    os.makedirs(central_images_train, exist_ok=True)
    os.makedirs(central_labels_train, exist_ok=True)
    os.makedirs(central_images_val, exist_ok=True)
    os.makedirs(central_labels_val, exist_ok=True)

    # Create directories for recognition training (CRNN)
    ocr_images_dir = os.path.join(ocr_dir, 'images')
    os.makedirs(ocr_images_dir, exist_ok=True)
    
    # Get a list of all image file basenames (e.g., 'img_010001')
    all_files = [f.split('.')[0] for f in os.listdir(source_dir) if f.endswith('.jpg')]
    
    processed_data = []

    print("Processing files...")
    for basename in all_files:
        img_path = os.path.join(source_dir, basename + '.jpg')
        txt_path = os.path.join(source_dir, basename + '.txt')

        # This check ensures we only process images that have a matching .txt file
        if not os.path.exists(txt_path):
            continue

        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        img_height, img_width, _ = image.shape

        with open(txt_path, 'r') as f:
            lines = f.readlines()
            
        data = {line.split(': ')[0]: line.split(': ')[1].strip() for line in lines}
        plate_text = data.get('plate')
        corners_str = data.get('corners')

        if not plate_text or not corners_str:
            continue

        # --- Part 1: Prepare data for YOLO Detector ---
        # This corrected line handles the comma issue in your .txt files
        corner_points_flat = list(map(int, corners_str.replace(',', ' ').split()))
        
        corners = np.array(corner_points_flat).reshape(4, 2)
        yolo_bbox = convert_corners_to_yolo(corners, img_width, img_height)
        yolo_label_content = f"0 {yolo_bbox[0]} {yolo_bbox[1]} {yolo_bbox[2]} {yolo_bbox[3]}"
        
        # --- Part 2: Prepare data for CRNN Recognizer ---
        x_min, y_min = np.min(corners, axis=0)
        x_max, y_max = np.max(corners, axis=0)
        cropped_plate = image[y_min:y_max, x_min:x_max]
        cropped_filename = f"{basename}_crop.png"
        cv2.imwrite(os.path.join(ocr_images_dir, cropped_filename), cropped_plate)

        # Store all info needed for later steps
        processed_data.append({
            'basename': basename,
            'plate_text': plate_text,
            'yolo_label': yolo_label_content,
            'cropped_filename': cropped_filename
        })

    # --- Part 3: Split data and write files ---
    train_data, val_data = train_test_split(processed_data, test_size=0.2, random_state=42)

    # Function to copy files to their final destinations
    def organize_files(data_split, img_dest, label_dest):
        for item in data_split:
            # Copy original image
            shutil.copy(os.path.join(source_dir, item['basename'] + '.jpg'), img_dest)
            # Write the YOLO label file
            with open(os.path.join(label_dest, item['basename'] + '.txt'), 'w') as f:
                f.write(item['yolo_label'])

    print("Organizing training and validation splits...")
    organize_files(train_data, central_images_train, central_labels_train)
    organize_files(val_data, central_images_val, central_labels_val)

    # Create the single labels.csv file for the CRNN model
    ocr_df_data = [{'filename': item['cropped_filename'], 'text': item['plate_text']} for item in processed_data]
    ocr_df = pd.DataFrame(ocr_df_data)
    ocr_df.to_csv(os.path.join(ocr_dir, 'labels.csv'), index=False)

    print("\nProcessing complete!")
    print(f" YOLO data ready at: {centralized_dir}")
    print(f" CRNN data ready at: {ocr_dir}")


SOURCE_DATA_DIR = r'C:\Users\harsh\Downloads\phase2\dataset\tbFcZE-RodoSol-ALPR\images\cars-me'
OUTPUT_BASE_DIR = r'C:\Users\harsh\Downloads\phase2\processed_data'

# Run the processing function
process_dataset(SOURCE_DATA_DIR, OUTPUT_BASE_DIR)