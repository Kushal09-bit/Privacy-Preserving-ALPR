import torch
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter
import pandas as pd
import os

from train_federated_final import CRNN

MODEL_PATH = 'crnn_federated.pth' 

LABEL_FILE = r'C:\Users\harsh\Downloads\phase2\processed_data\ocr_dataset\labels.csv'

TEST_IMAGE_PATH = r'C:\Users\harsh\Downloads\phase2\dataset\tbFcZE-RodoSol-ALPR\images\cars-me\img_015000.jpg' # <--- IMPORTANT: CHANGE THIS

IMG_WIDTH = 200
IMG_HEIGHT = 50

df = pd.read_csv(LABEL_FILE)
all_text = ''.join(df['text'].tolist())
char_counts = Counter(all_text)
chars = sorted(char_counts.keys())
BLANK_TOKEN = "¶" 
chars.insert(0, BLANK_TOKEN)
# Create the reverse mapping to convert numbers back to characters
index_map = {i: char for i, char in enumerate(chars)}
vocab_size = len(chars)

print(f"Vocabulary restored with {vocab_size} characters: {''.join(chars)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CRNN(num_chars=vocab_size).to(device)

# Load the saved weights
print(f"Loading model weights from: {MODEL_PATH}")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

model.eval()

def decode_prediction(preds, index_to_char_map):
    preds = preds.argmax(dim=2)
    preds = preds.squeeze(1)
    
    # Greedy decoding: remove duplicates and blank tokens
    decoded_text = []
    for i, token_index in enumerate(preds):
        if token_index != 0 and (i == 0 or token_index != preds[i-1]):
            decoded_text.append(index_to_char_map[token_index.item()])
            
    return "".join(decoded_text)

def predict(image_path):
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    try:
        image = Image.open(image_path).convert('L') # Convert to grayscale
    except FileNotFoundError:
        print(f"Error: The file '{image_path}' was not found.")
        return None
    
    image_tensor = transform(image).to(device)
    
    image_tensor = image_tensor.unsqueeze(0) 
    
    with torch.no_grad():
        output = model(image_tensor)
    
    output = output.permute(1, 0, 2)
    
    predicted_text = decode_prediction(output, index_map)
    return predicted_text

if __name__ == '__main__':
    predicted_plate = predict(TEST_IMAGE_PATH)
    if predicted_plate is not None:
        print("\n--- Prediction Result ---")
        print(f"Predicted License Plate Text: {predicted_plate}")