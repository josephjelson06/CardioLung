"""
Lung data preprocessing module
Handles loading and processing of respiratory sound data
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


logger = setup_logger('lung_preprocessing')


class LungDataProcessor:
    """Processor for lung/respiratory sound data"""
    
    def __init__(self, data_path: str = config.LUNG_DATA_PATH):
        self.data_path = data_path
        self.output_path = config.PROCESSED_LUNG_PATH
        self.audio_folder = os.path.join(data_path, 'audio_and_txt_files')
        ensure_dir(self.output_path)
        
    def get_label_from_txt(self, txt_file_path: str) -> str:
        """
        Extract label from accompanying text file
        
        Args:
            txt_file_path: Path to .txt annotation file
            
        Returns:
            Label string ('Normal', 'Crackle', 'Wheeze', or 'Both')
        """
        has_crackles = False
        has_wheezes = False
        
        try:
            with open(txt_file_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split('\t')
                    if len(parts) >= 4:
                        # parts[2] is crackles, parts[3] is wheezes
                        if int(parts[2]) == 1:
                            has_crackles = True
                        if int(parts[3]) == 1:
                            has_wheezes = True
            
            if has_crackles and has_wheezes:
                return 'Both'
            elif has_crackles:
                return 'Crackle'
            elif has_wheezes:
                return 'Wheeze'
            else:
                return 'Normal'
        
        except Exception as e:
            logger.error(f"Error reading {txt_file_path}: {str(e)}")
            return 'Normal'
    
    def load_dataset_info(self) -> pd.DataFrame:
        """
        Load and process dataset information
        
        Returns:
            DataFrame with file paths and labels
        """
        records = []
        
        if not os.path.exists(self.audio_folder):
            logger.error(f"Audio folder not found: {self.audio_folder}")
            return pd.DataFrame()
        
        # Process all WAV files
        for filename in os.listdir(self.audio_folder):
            if filename.endswith('.wav'):
                base_name = os.path.splitext(filename)[0]
                txt_filename = f"{base_name}.txt"
                
                wav_path = os.path.join(self.audio_folder, filename)
                txt_path = os.path.join(self.audio_folder, txt_filename)
                
                if os.path.exists(txt_path):
                    label = self.get_label_from_txt(txt_path)
                    records.append({
                        'file_path': wav_path,
                        'label': label
                    })
        
        df = pd.DataFrame(records)
        logger.info(f"Loaded {len(df)} lung samples")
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
            # Apply more augmentation for minority classes
            num_augmentations = 3 if label in ['Both', 'Wheeze'] else 2
            
            if augment:
                for i in range(num_augmentations):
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
        logger.info("Starting lung data processing...")
        
        # Load dataset info
        df = self.load_dataset_info()
        
        if len(df) == 0:
            logger.error("No data found to process!")
            return
        
        # Process each file
        processed_count = 0
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing lung data"):
            file_path = row['file_path']
            label = row['label']
            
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
        logger.info("Loading processed lung data...")
        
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
        
        # Add channel dimension for CNN
        X = X[..., np.newaxis]
        
        logger.info(f"Loaded {len(X)} samples with shape {X.shape}")
        
        return X, y


def main():
    """Main function for standalone execution"""
    processor = LungDataProcessor()
    processor.process_dataset(augment=True)


if __name__ == '__main__':
    main()
