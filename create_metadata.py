import os
import pandas as pd

# --- Configuration ---
# Define the paths to your datasets
DATA_DIR = 'data'
RAVDESS_DIR = os.path.join(DATA_DIR, 'RAVDESS')
CREMAD_DIR = os.path.join(DATA_DIR, 'CREMA-D', 'AudioWAV')
OUTPUT_CSV = 'metadata.csv'

# --- Mappings ---
# RAVDESS emotion mapping (filename part 3)
RAVDESS_EMOTIONS = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

# CREMA-D emotion mapping (filename part 3)
CREMAD_EMOTIONS = {
    'ANG': 'angry', 'DIS': 'disgust', 'FEA': 'fearful',
    'HAP': 'happy', 'NEU': 'neutral', 'SAD': 'sad'
}

# Final mapping to our binary stress labels
STRESS_MAP = {
    'angry': 1, 'fearful': 1, 'disgust': 1, 'sad': 1,
    'calm': 0, 'neutral': 0, 'happy': 0, 'surprised': 0
}


def parse_ravdess_filename(filename):
    """Parses a RAVDESS filename to extract the emotion."""
    try:
        parts = filename.split('.')[0].split('-')
        emotion_code = parts[2]
        return RAVDESS_EMOTIONS.get(emotion_code)
    except:
        return None


def parse_cremad_filename(filename):
    """Parses a CREMA-D filename to extract the emotion."""
    try:
        parts = filename.split('.')[0].split('_')
        emotion_code = parts[2]
        return CREMAD_EMOTIONS.get(emotion_code)
    except:
        return None


def main():
    """Main function to create the metadata CSV."""
    metadata_list = []
    
    print("Processing RAVDESS dataset...")
    # Walk through all actor folders in RAVDESS
    for root, _, files in os.walk(RAVDESS_DIR):
        for filename in files:
            if filename.endswith('.wav'):
                emotion = parse_ravdess_filename(filename)
                if emotion and emotion in STRESS_MAP:
                    file_path = os.path.join(root, filename)
                    metadata_list.append({
                        'file_path': file_path,
                        'emotion': emotion,
                        'stress_label': STRESS_MAP[emotion],
                        'dataset_source': 'RAVDESS'
                    })

    print(f"Found {len(metadata_list)} valid files in RAVDESS.")
    
    print("\nProcessing CREMA-D dataset...")
    # List all files in the CREMA-D directory
    initial_count = len(metadata_list)
    for filename in os.listdir(CREMAD_DIR):
        if filename.endswith('.wav'):
            emotion = parse_cremad_filename(filename)
            if emotion and emotion in STRESS_MAP:
                file_path = os.path.join(CREMAD_DIR, filename)
                metadata_list.append({
                    'file_path': file_path,
                    'emotion': emotion,
                    'stress_label': STRESS_MAP[emotion],
                    'dataset_source': 'CREMA-D'
                })
    
    cremad_found = len(metadata_list) - initial_count
    print(f"Found {cremad_found} valid files in CREMA-D.")

    # Create a pandas DataFrame
    df = pd.DataFrame(metadata_list)

    print(f"\nTotal audio files processed: {len(df)}")
    print("\nDataFrame Head:")
    print(df.head())
    
    print("\nStress Label Distribution:")
    print(df['stress_label'].value_counts())

    # Save the DataFrame to a CSV file
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Metadata successfully saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()