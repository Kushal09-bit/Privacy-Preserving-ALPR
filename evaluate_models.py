import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter
import numpy as np
import os
from train_federated_final import CRNN, OCRDataset

# ========================
# CONFIGURATION
# ========================
OCR_DATA_DIR = r'C:\Users\harsh\Downloads\phase2\processed_data\ocr_dataset'
IMAGE_DIR = os.path.join(OCR_DATA_DIR, 'images')
LABEL_FILE = os.path.join(OCR_DATA_DIR, 'labels.csv')

# Model paths
CENTRALIZED_MODEL_PATH = 'crnn_pytorch.pth'
FEDERATED_MODEL_PATH = 'crnn_federated.pth'

IMG_WIDTH = 200
IMG_HEIGHT = 50
BATCH_SIZE = 32

# ========================
# SETUP VOCABULARY
# ========================
df = pd.read_csv(LABEL_FILE)
all_text = ''.join(df['text'].tolist())
char_counts = Counter(all_text)
chars = sorted(char_counts.keys())
BLANK_TOKEN = "¶"
chars.insert(0, BLANK_TOKEN)
char_map = {char: i for i, char in enumerate(chars)}
index_map = {i: char for i, char in enumerate(chars)}
vocab_size = len(chars)

print(f"Vocabulary size: {vocab_size}")
print(f"Characters: {''.join(chars)}")

# ========================
# GREEDY CTC DECODER
# ========================
def greedy_decode(log_probs, blank_idx=0):
    """
    Greedy decoding for CTC output
    """
    predictions = torch.argmax(log_probs, dim=2)  # [batch, time]
    decoded_sequences = []
    
    for pred in predictions:
        decoded = []
        prev_idx = None
        for idx in pred:
            idx = idx.item()
            if idx != blank_idx and idx != prev_idx:
                decoded.append(idx)
            prev_idx = idx
        decoded_sequences.append(decoded)
    
    return decoded_sequences

# ========================
# EVALUATION FUNCTION
# ========================
def evaluate_model(model, dataloader, device, model_name="Model"):
    """
    Comprehensive evaluation of CRNN model
    Returns: character accuracy, plate accuracy (N), plate accuracy (N-1)
    """
    model.eval()
    
    total_chars = 0
    correct_chars = 0
    total_plates = 0
    correct_plates_n = 0  # All characters correct
    correct_plates_n1 = 0  # At most 1 character wrong
    
    with torch.no_grad():
        for images, labels, label_lengths in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)
            
            # Forward pass
            log_probs = model(images)  # [time, batch, vocab]
            
            # Decode predictions
            decoded = greedy_decode(log_probs.transpose(0, 1))  # [batch, time]
            
            # Convert labels to text
            start = 0
            for batch_idx, length in enumerate(label_lengths):
                # Ground truth
                gt_indices = labels[start:start + length].cpu().numpy()
                gt_text = ''.join([index_map[idx] for idx in gt_indices])
                
                # Prediction
                pred_indices = decoded[batch_idx]
                pred_text = ''.join([index_map[idx] for idx in pred_indices])
                
                # Character-level accuracy
                max_len = max(len(gt_text), len(pred_text))
                correct_chars += sum(1 for i in range(min(len(gt_text), len(pred_text))) 
                                    if gt_text[i] == pred_text[i])
                total_chars += len(gt_text)
                
                # Plate-level accuracy (N - all correct)
                if gt_text == pred_text:
                    correct_plates_n += 1
                
                # Plate-level accuracy (N-1 - at most 1 wrong)
                errors = sum(1 for i in range(max_len) 
                           if i >= len(gt_text) or i >= len(pred_text) 
                           or gt_text[i] != pred_text[i])
                if errors <= 1:
                    correct_plates_n1 += 1
                
                total_plates += 1
                start += length
    
    char_accuracy = (correct_chars / total_chars) * 100 if total_chars > 0 else 0
    plate_accuracy_n = (correct_plates_n / total_plates) * 100 if total_plates > 0 else 0
    plate_accuracy_n1 = (correct_plates_n1 / total_plates) * 100 if total_plates > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"{model_name} Evaluation Results:")
    print(f"{'='*60}")
    print(f"Character-Level Accuracy: {char_accuracy:.2f}%")
    print(f"Plate-Level Accuracy (N - All Correct): {plate_accuracy_n:.2f}%")
    print(f"Plate-Level Accuracy (N-1 - ≤1 Error): {plate_accuracy_n1:.2f}%")
    print(f"Total Characters Evaluated: {total_chars}")
    print(f"Total Plates Evaluated: {total_plates}")
    print(f"{'='*60}\n")
    
    return {
        'char_accuracy': char_accuracy,
        'plate_accuracy_n': plate_accuracy_n,
        'plate_accuracy_n1': plate_accuracy_n1,
        'total_chars': total_chars,
        'total_plates': total_plates
    }

# ========================
# MAIN EVALUATION
# ========================
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Prepare test dataset (use validation split)
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    
    val_dataset = OCRDataset(val_df, IMAGE_DIR, IMG_WIDTH, IMG_HEIGHT, char_map)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            collate_fn=OCRDataset.collate_fn)
    
    print(f"Validation set size: {len(val_dataset)} samples\n")
    
    # ========================
    # EVALUATE CENTRALIZED MODEL
    # ========================
    if os.path.exists(CENTRALIZED_MODEL_PATH):
        print("Loading Centralized Model...")
        centralized_model = CRNN(num_chars=vocab_size).to(device)
        centralized_model.load_state_dict(torch.load(CENTRALIZED_MODEL_PATH, map_location=device))
        
        centralized_results = evaluate_model(centralized_model, val_loader, device, 
                                             "Centralized CRNN")
    else:
        print(f"Centralized model not found at {CENTRALIZED_MODEL_PATH}\n")
        centralized_results = None
    
    # ========================
    # EVALUATE FEDERATED MODEL
    # ========================
    if os.path.exists(FEDERATED_MODEL_PATH):
        print("Loading Federated Model...")
        federated_model = CRNN(num_chars=vocab_size).to(device)
        federated_model.load_state_dict(torch.load(FEDERATED_MODEL_PATH, map_location=device))
        
        federated_results = evaluate_model(federated_model, val_loader, device, 
                                           "Federated CRNN")
    else:
        print(f"Federated model not found at {FEDERATED_MODEL_PATH}\n")
        federated_results = None
    
    # ========================
    # COMPARISON
    # ========================
    if centralized_results and federated_results:
        print(f"\n{'='*60}")
        print("CENTRALIZED vs FEDERATED COMPARISON")
        print(f"{'='*60}")
        
        char_gap = centralized_results['char_accuracy'] - federated_results['char_accuracy']
        plate_gap = centralized_results['plate_accuracy_n'] - federated_results['plate_accuracy_n']
        
        print(f"Character Accuracy Gap: {char_gap:+.2f}%")
        print(f"Plate Accuracy Gap: {plate_gap:+.2f}%")
        print(f"\nInterpretation:")
        if abs(char_gap) < 5:
            print("✅ Federated learning achieves comparable accuracy to centralized!")
        elif char_gap > 0:
            print("⚠️ Federated model slightly underperforms centralized (acceptable trade-off for privacy)")
        else:
            print("✨ Federated model outperforms centralized!")
        print(f"{'='*60}\n")
        
        # Save results to CSV
        results_df = pd.DataFrame({
            'Model': ['Centralized', 'Federated'],
            'Character_Accuracy': [centralized_results['char_accuracy'], federated_results['char_accuracy']],
            'Plate_Accuracy_N': [centralized_results['plate_accuracy_n'], federated_results['plate_accuracy_n']],
            'Plate_Accuracy_N1': [centralized_results['plate_accuracy_n1'], federated_results['plate_accuracy_n1']]
        })
        results_df.to_csv('evaluation_results.csv', index=False)
        print("Results saved to 'evaluation_results.csv'")
