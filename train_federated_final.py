import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter, OrderedDict
import numpy as np
import os

# CONFIGURATION
OCR_DATA_DIR = r'C:\Users\harsh\Downloads\phase2\processed_data\ocr_dataset'
IMAGE_DIR = os.path.join(OCR_DATA_DIR, 'images')
LABEL_FILE = os.path.join(OCR_DATA_DIR, 'labels.csv')
IMG_WIDTH = 200
IMG_HEIGHT = 50
NUM_CLIENTS = 3
NUM_ROUNDS = 50
CLIENT_EPOCHS = 5 
BATCH_SIZE = 16
LEARNING_RATE = 0.0005

# DATASET, VOCABULARY, AND MODEL DEFINITIONS (UNCHANGED)
df = pd.read_csv(LABEL_FILE)
all_text = ''.join(df['text'].tolist())
char_counts = Counter(all_text)
chars = sorted(char_counts.keys())
BLANK_TOKEN = "¶" 
chars.insert(0, BLANK_TOKEN)
char_map = {char: i for i, char in enumerate(chars)}
vocab_size = len(chars)
print(f"Vocabulary: {''.join(chars)}")

class OCRDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.df.iloc[idx, 0])
        image = Image.open(img_name).convert('L')
        label_text = self.df.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        label_encoded = [char_map[char] for char in label_text]
        return image, torch.tensor(label_encoded)

transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

class CRNN(nn.Module):
    def __init__(self, num_chars):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.AdaptiveAvgPool2d((1, None))
        )
        self.rnn = nn.LSTM(512, 256, bidirectional=True, num_layers=2, batch_first=True, dropout=0.5)
        self.fc = nn.Linear(512, num_chars)
    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        assert h == 1
        x = x.squeeze(2).permute(0, 2, 1)
        x, _ = self.rnn(x)
        x = self.fc(x).log_softmax(2)
        return x

# SIMPLIFIED FEDERATED LEARNING IMPLEMENTATION

# --- 1. Data Splitting ---
client_dfs = np.array_split(df.sample(frac=1, random_state=42), NUM_CLIENTS)
client_datasets = [OCRDataset(client_df, IMAGE_DIR, transform=transform) for client_df in client_dfs]
print(f"Data split into {len(client_datasets)} datasets of ~{len(client_datasets[0])} samples each.")

# --- 2. Client Training Function ---
def client_update(client_model, client_data, client_epochs, device):
    def collate_fn(batch):
        images, labels = zip(*batch)
        images = torch.stack(images, 0)
        label_lengths = torch.IntTensor([len(label) for label in labels])
        labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=0)
        return images, labels, label_lengths

    data_loader = DataLoader(client_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    criterion = nn.CTCLoss(blank=char_map[BLANK_TOKEN], zero_infinity=True)
    optimizer = optim.Adam(client_model.parameters(), lr=LEARNING_RATE)
    
    for _ in range(client_epochs):
        for images, labels, label_lengths in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)
            
            optimizer.zero_grad()
            outputs = client_model(images)
            log_probs = outputs.permute(1, 0, 2)
            input_lengths = torch.full(size=(images.size(0),), fill_value=log_probs.size(0), dtype=torch.long)
            loss = criterion(log_probs, labels, input_lengths, label_lengths)
            loss.backward()
            optimizer.step()
    return client_model.state_dict()

# --- 3. Server Aggregation Function ---
def server_aggregate(global_model_state, client_updates):
    """This function averages the updates from clients to update the global model."""
    global_dict = global_model_state
    
    for k in global_dict.keys():
        if torch.is_floating_point(client_updates[0][k]):
            global_dict[k] = torch.stack([client_updates[i][k] for i in range(len(client_updates))], 0).mean(0)
        else:
            global_dict[k] = client_updates[0][k]
        
    return global_dict

def run_federated_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    global_model = CRNN(vocab_size).to(device)
    client_models = [CRNN(vocab_size).to(device) for _ in range(NUM_CLIENTS)]
    
    for model in client_models:
        model.load_state_dict(global_model.state_dict())

    print("\n--- Starting Federated Training ---")
    for r in range(NUM_ROUNDS):
        print(f"\nRound {r+1}/{NUM_ROUNDS}")
        
        round_updates = []
        
        for i in range(NUM_CLIENTS):
            updated_state_dict = client_update(client_models[i], client_datasets[i], CLIENT_EPOCHS, device)
            round_updates.append(updated_state_dict)
            print(f"  > Client {i+1} training complete.")

        new_global_state = server_aggregate(global_model.state_dict(), round_updates)
        global_model.load_state_dict(new_global_state)
        
        for model in client_models:
            model.load_state_dict(global_model.state_dict())
        
        print(f"  > Server averaged weights and updated all models.")

    torch.save(global_model.state_dict(), 'crnn_federated.pth')
    print("\n Federated training complete. Model saved as crnn_federated.pth")

if __name__ == '__main__':
    run_federated_training()