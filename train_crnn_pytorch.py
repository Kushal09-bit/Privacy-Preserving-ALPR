import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter
from sklearn.model_selection import train_test_split

# CONFIGURATION
OCR_DATA_DIR = r'C:\Users\harsh\Downloads\phase2\processed_data\ocr_dataset'
IMAGE_DIR = os.path.join(OCR_DATA_DIR, 'images')
LABEL_FILE = os.path.join(OCR_DATA_DIR, 'labels.csv')
IMG_WIDTH = 200
IMG_HEIGHT = 50
BATCH_SIZE = 32
EPOCHS = 300 
LEARNING_RATE = 0.0005

# 1. DATASET AND VOCABULARY SETUP
df = pd.read_csv(LABEL_FILE)
all_text = ''.join(df['text'].tolist())
char_counts = Counter(all_text)
chars = sorted(char_counts.keys())
BLANK_TOKEN = "¶" 
chars.insert(0, BLANK_TOKEN)
char_map = {char: i for i, char in enumerate(chars)}
index_map = {i: char for i, char in enumerate(chars)}
vocab_size = len(chars)
print(f"Vocabulary created with {vocab_size} characters: {''.join(chars)}")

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

train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
train_dataset = OCRDataset(train_df, IMAGE_DIR, transform=transform)
val_dataset = OCRDataset(val_df, IMAGE_DIR, transform=transform)

def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, 0)
    label_lengths = torch.IntTensor([len(label) for label in labels])
    labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=0)
    return images, labels, label_lengths

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)


# 2. CRNN MODEL ARCHITECTURE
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
        assert h == 1, "The height of the CNN output must be 1"
        x = x.squeeze(2)
        x = x.permute(0, 2, 1)
        
        x, _ = self.rnn(x)
        
        x = self.fc(x)
        x = x.log_softmax(2)
        return x


# 3. TRAINING AND VALIDATION LOOP
def train_recognizer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    model = CRNN(num_chars=vocab_size).to(device)
    criterion = nn.CTCLoss(blank=char_map[BLANK_TOKEN], zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting CRNN training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for i, (images, labels, label_lengths) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            log_probs = outputs.permute(1, 0, 2) 
            input_lengths = torch.full(size=(images.size(0),), fill_value=log_probs.size(0), dtype=torch.long)
            
            loss = criterion(log_probs, labels, input_lengths, label_lengths)
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f'Epoch [{epoch+1}/{EPOCHS}], Average Training Loss: {epoch_loss/len(train_loader):.4f}')

    print("\n CRNN training complete.")
    torch.save(model.state_dict(), 'crnn_pytorch.pth')
    print("Model state dictionary saved as crnn_pytorch.pth")

if __name__ == '__main__':
    train_recognizer()