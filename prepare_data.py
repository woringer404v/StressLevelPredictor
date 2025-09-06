import pandas as pd
import numpy as np
import os
import torch
import librosa
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm.notebook import tqdm

# --- Configuration ---
# Use a dictionary for cleaner management of parameters
CONFIG = {
    "sample_rate": 22050,
    "n_mfcc": 40, # Number of MFCC features
    "fixed_length_seconds": 4.0, # All clips will be padded/truncated to this
    "batch_size": 32
}

class AudioDataset(Dataset):
    """Custom PyTorch Dataset for audio files."""
    def __init__(self, metadata_df, config):
        self.df = metadata_df
        self.config = config
        self.fixed_length_samples = int(config['fixed_length_seconds'] * config['sample_rate'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path = row['file_path']
        label = row['stress_label']

        # Load audio file
        y, sr = librosa.load(file_path, sr=self.config['sample_rate'])

        # --- Padding / Truncating ---
        if len(y) > self.fixed_length_samples:
            # Truncate if longer
            y = y[:self.fixed_length_samples]
        else:
            # Pad with zeros if shorter
            padding = self.fixed_length_samples - len(y)
            y = np.pad(y, (0, padding), 'constant')

        # --- Feature Extraction (MFCCs) ---
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.config['n_mfcc'])
        
        # --- Normalization ---
        # A simple but effective instance-wise normalization
        mfccs = (mfccs - np.mean(mfccs)) / np.std(mfccs)

        # --- Convert to PyTorch Tensors ---
        mfccs_tensor = torch.tensor(mfccs, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        # Add a "channel" dimension for the CNN model
        # Shape becomes (1, n_mfcc, time_steps)
        mfccs_tensor = mfccs_tensor.unsqueeze(0)

        return mfccs_tensor, label_tensor

def create_dataloaders(metadata_path, config):
    """Splits data and creates PyTorch DataLoaders."""
    df = pd.read_csv(metadata_path)
    
    # Split data into train, validation, and test sets (70-15-15 split)
    # First, split into train (70%) and temp (30%)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df['stress_label']
    )
    # Then, split temp into validation (15%) and test (15%)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df['stress_label']
    )

    print(f"Training set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")

    # Create Datasets
    train_dataset = AudioDataset(train_df, config)
    val_dataset = AudioDataset(val_df, config)
    test_dataset = AudioDataset(test_df, config)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2
    )
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    METADATA_PATH = 'metadata_with_durations.csv'
    if not os.path.exists(METADATA_PATH):
        print(f"Error: {METADATA_PATH} not found. Please run the EDA notebook first.")
    else:
        print("Creating DataLoaders...")
        train_loader, val_loader, test_loader = create_dataloaders(METADATA_PATH, CONFIG)
        
        # --- Sanity Check ---
        # Let's check the output of one batch from the train_loader
        print("\n--- Sanity Check ---")
        try:
            X_batch, y_batch = next(iter(train_loader))
            print(f"Feature batch shape: {X_batch.shape}")
            print(f"Label batch shape: {y_batch.shape}")
            print(f"Data type of features: {X_batch.dtype}")
            print(f"Data type of labels: {y_batch.dtype}")
            print("\n✅ Data preparation pipeline is working correctly!")
        except Exception as e:
            print(f"\n❌ An error occurred during the sanity check: {e}")
            print("This might be a one-time issue on some systems. If it persists, try setting num_workers=0 in the DataLoader.")