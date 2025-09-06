import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

# Import our data preparation functions and config
from prepare_data import create_dataloaders, CONFIG

# --- 1. Model Architectures ---

class CNNModel(nn.Module):
    def __init__(self, input_shape):
        super(CNNModel, self).__init__()
        # Input shape: (batch, channels, n_mfcc, time_steps)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        
        # Flatten the output for the fully connected layer
        # We need to calculate the flattened size based on input shape
        self.flatten = nn.Flatten()
        
        # Dummy forward pass to calculate the flattened size
        with torch.no_grad():
            dummy_input = torch.randn(1, *input_shape)
            dummy_output = self.pool3(self.relu3(self.bn3(self.conv3(self.pool2(self.relu2(self.bn2(self.conv2(self.pool1(self.relu1(self.bn1(self.conv1(dummy_input))))))))))))
            flattened_size = dummy_output.shape[1] * dummy_output.shape[2] * dummy_output.shape[3]

        self.fc1 = nn.Linear(flattened_size, 128)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(128, 2) # 2 classes: Not Stressed, Stressed

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super(LSTMModel, self).__init__()
        # input_size here is n_mfcc
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 2) # 2 classes

    def forward(self, x):
        # x shape: (batch, channels, n_mfcc, time_steps)
        # LSTM expects (batch, seq_len, features)
        # So we squeeze the channel dim and permute
        x = x.squeeze(1) # -> (batch, n_mfcc, time_steps)
        x = x.permute(0, 2, 1) # -> (batch, time_steps, n_mfcc)
        
        # LSTM forward pass
        # We only need the output of the last time step
        _, (hidden, _) = self.lstm(x)
        # Use the hidden state of the last layer
        x = hidden[-1]
        
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- 2. Training and Evaluation Loop ---

def train_epoch(model, data_loader, loss_fn, optimizer, device):
    model.train()
    total_loss, total_acc = 0, 0
    for X, y in data_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(X)
        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        acc = (outputs.argmax(1) == y).sum().item()
        total_acc += acc / len(y)
        
    return total_loss / len(data_loader), total_acc / len(data_loader)

def evaluate_epoch(model, data_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, y)
            total_loss += loss.item()
            
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    return total_loss / len(data_loader), accuracy, precision, recall, f1

# --- 3. Main Execution ---

if __name__ == '__main__':
    NUM_EPOCHS = 20 
    METADATA_PATH = 'metadata_with_durations.csv'
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load data
    train_loader, val_loader, _ = create_dataloaders(METADATA_PATH, CONFIG)

    # --- Handle Class Imbalance ---
    print("Calculating class weights for handling imbalance...")
    train_df = pd.read_csv(METADATA_PATH) # Reload to get all labels for weight calculation
    y_train = train_df['stress_label'].values
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Calculated Weights: {weights_tensor.cpu().numpy()}")

    # Define weighted loss function
    loss_fn = nn.CrossEntropyLoss(weight=weights_tensor)
    
    # --- Get Input Shape for CNN from a sample batch ---
    sample_batch, _ = next(iter(train_loader))
    cnn_input_shape = sample_batch.shape[1:] # (channels, n_mfcc, time_steps)
    lstm_input_size = sample_batch.shape[2] # n_mfcc for LSTM
    
    # --- Models to Benchmark ---
    models_to_train = {
        "CNN": CNNModel(input_shape=cnn_input_shape),
        "LSTM": LSTMModel(input_size=lstm_input_size)
    }

    for model_name, model in models_to_train.items():
        print(f"\n--- Training {model_name} Model ---")
        model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        best_val_f1 = -1.0
        
        for epoch in range(NUM_EPOCHS):
            train_loss, train_acc = train_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss, val_acc, val_prec, val_recall, val_f1 = evaluate_epoch(model, val_loader, loss_fn, device)

            print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
            print(f"\tTrain -> Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            print(f"\tVal   -> Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, P: {val_prec:.4f}, R: {val_recall:.4f}")

            # Save the best model based on validation F1-score
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                save_path = f"best_{model_name.lower()}_model.pth"
                torch.save(model.state_dict(), save_path)
                print(f"\t ✨ New best model saved to {save_path} (F1: {best_val_f1:.4f})")