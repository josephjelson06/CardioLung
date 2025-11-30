"""
Cardio data preprocessing module
Handles loading and processing of heart sound data
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Tuple, List
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import config
from src.utils.audio_utils import load_and_preprocess_audio, extract_mel_spectrogram, augment_audio
from src.utils.file_utils import setup_logger, ensure_dir


logger = setup_logger('cardio_preprocessing')


class CardioDataProcessor:
    """Processor for cardio/heart sound data"""
    
    def __init__(self, data_path: str = config.CARDIO_DATA_PATH):
        self.data_path = data_path
        self.output_path = config.PROCESSED_CARDIO_PATH
        ensure_dir(self.output_path)
        
    def load_dataset_info(self) -> pd.DataFrame:
        """
        Load and combine dataset information from CSV files
        
        Returns:
            DataFrame with file paths and labels
        """
        records = []
        
        # Load set_a
        set_a_csv = os.path.join(self.data_path, 'set_a.csv')
        if os.path.exists(set_a_csv):
            df_a = pd.read_csv(set_a_csv)
            for _, row in df_a.iterrows():
                file_path = os.path.join(self.data_path, row['fname'])
                if os.path.exists(file_path):
                    records.append({
                        'file_path': file_path,
                        'label': row['label']
                    })
        
        # Load set_b
        set_b_csv = os.path.join(self.data_path, 'set_b.csv')
        if os.path.exists(set_b_csv):
            df_b = pd.read_csv(set_b_csv)
            for _, row in df_b.iterrows():
                file_path = os.path.join(self.data_path, row['fname'])
                if os.path.exists(file_path):
                    records.append({
                        'file_path': file_path,
                        'label': row['label']
                    })
        
        # Also check directories directly
        for folder in ['set_a', 'set_b']:
            folder_path = os.path.join(self.data_path, folder)
            if os.path.exists(folder_path):
                for filename in os.listdir(folder_path):
                    if filename.endswith('.wav') and '__' in filename:
                        label = filename.split('__')[0]
                        if 'unlabelled' not in label.lower():
                            file_path = os.path.join(folder_path, filename)
                            # Avoid duplicates
                            if not any(r['file_path'] == file_path for r in records):
                                records.append({
                                    'file_path': file_path,
                                    'label': label
                                })
        
        df = pd.DataFrame(records)
        logger.info(f"Loaded {len(df)} cardio samples")
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def process_single_file(
        self,
        file_path: str,
        label: str,
        augment: bool = False
    ) -> List[Tuple[np.ndarray, str]]:
        """
        Process a single audio file
        
        Args:
            file_path: Path to audio file
            label: Label for the file
            augment: Whether to create augmented versions
            
        Returns:
            List of (spectrogram, label) tuples
        """
        results = []
        
        try:
            # Load and preprocess audio
            audio, sr = load_and_preprocess_audio(file_path)
            
            # Extract mel spectrogram
            mel_spec = extract_mel_spectrogram(audio, sr)
            results.append((mel_spec, label))
            
            # Create augmented versions if requested
            if augment:
                for i in range(2):  # Create 2 augmented versions
                    aug_audio = augment_audio(audio, sr)
                    aug_spec = extract_mel_spectrogram(aug_audio, sr)
                    results.append((aug_spec, label))
        
        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
        
        return results
    
    def process_dataset(self, augment: bool = True) -> None:
        """
        Process entire dataset and save spectrograms
        
        Args:
            augment: Whether to apply data augmentation
        """
        logger.info("Starting cardio data processing...")
        
        # Load dataset info
        df = self.load_dataset_info()
        
        # Process each file
        processed_count = 0
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing cardio data"):
            file_path = row['file_path']
            label = row['label']
            
            # Skip unlabelled data
            if 'unlabelled' in label.lower():
                continue
            
            # Process file
            results = self.process_single_file(file_path, label, augment=augment)
            
            # Save each result
            for spec_idx, (spectrogram, spec_label) in enumerate(results):
                base_filename = os.path.basename(file_path).replace('.wav', '')
                if spec_idx > 0:
                    output_filename = f"{spec_label}_{base_filename}_aug{spec_idx}.npy"
                else:
                    output_filename = f"{spec_label}_{base_filename}.npy"
                
                output_path = os.path.join(self.output_path, output_filename)
                np.save(output_path, spectrogram)
                processed_count += 1
        
        logger.info(f"Processing complete! Saved {processed_count} spectrograms to {self.output_path}")
    
    def load_processed_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load processed spectrograms from disk
        
        Returns:
            Tuple of (features, labels)
        """
        logger.info("Loading processed cardio data...")
        
        spectrograms = []
        labels = []
        
        for filename in tqdm(os.listdir(self.output_path), desc="Loading spectrograms"):
            if filename.endswith('.npy'):
                label = filename.split('_')[0]
                file_path = os.path.join(self.output_path, filename)
                spectrogram = np.load(file_path)
                spectrograms.append(spectrogram)
                labels.append(label)
        
        X = np.array(spectrograms)
        y = np.array(labels)
        
        # Convert grayscale to RGB for transfer learning models
        X = np.repeat(X[..., np.newaxis], 3, axis=-1)
        
        logger.info(f"Loaded {len(X)} samples with shape {X.shape}")
        
        return X, y


def main():
    """Main function for standalone execution"""
    processor = CardioDataProcessor()
    processor.process_dataset(augment=True)


if __name__ == '__main__':
    main()
