"""
Cardio model training module
Uses EfficientNetV2 transfer learning for heart sound classification
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix
from typing import Tuple
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dropout, Dense, Resizing,
    RandomFlip, RandomRotation, Input
)
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import config
from src.preprocessing.cardio_preprocessing import CardioDataProcessor
from src.utils.file_utils import setup_logger, ensure_dir


logger = setup_logger('cardio_training')


class CardioModelTrainer:
    """Trainer for cardio/heart sound classification model"""
    
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.history = None
        ensure_dir(config.MODELS_DIR)
        
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and prepare data for training
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        logger.info("Loading processed data...")
        processor = CardioDataProcessor()
        X, y = processor.load_processed_data()
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)
        
        logger.info(f"Classes: {self.label_encoder.classes_}")
        logger.info(f"Number of classes: {len(self.label_encoder.classes_)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y_categorical
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=config.VAL_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y_train
        )
        
        # Normalize
        X_train = X_train.astype('float32') / 255.0
        X_val = X_val.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Test samples: {len(X_test)}")
        
        # Save label encoder
        joblib.dump(self.label_encoder, config.CARDIO_ENCODER_PATH)
        logger.info(f"Saved label encoder to {config.CARDIO_ENCODER_PATH}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def calculate_class_weights(self, y_train: np.ndarray) -> dict:
        """Calculate class weights for handling imbalanced data"""
        y_train_integers = np.argmax(y_train, axis=1)
        class_weights_array = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train_integers),
            y=y_train_integers
        )
        class_weights_dict = dict(enumerate(class_weights_array))
        
        logger.info("Class weights:")
        for i, weight in class_weights_dict.items():
            logger.info(f"  {self.label_encoder.classes_[i]}: {weight:.2f}")
        
        return class_weights_dict
    
    def build_model(self, input_shape: tuple, num_classes: int) -> Sequential:
        """
        Build EfficientNetV2 transfer learning model
        
        Args:
            input_shape: Input shape (height, width, channels)
            num_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        logger.info("Building model architecture...")
        
        # Data augmentation layers
        data_augmentation = Sequential([
            RandomFlip("horizontal"),
            RandomRotation(0.05),
        ], name="data_augmentation")
        
        # Base pre-trained model
        base_model = EfficientNetV2B0(
            weights='imagenet',
            include_top=False,
            input_shape=(config.CARDIO_IMG_SIZE, config.CARDIO_IMG_SIZE, 3)
        )
        base_model.trainable = False
        
        # Build full model
        model = Sequential([
            Input(shape=input_shape),
            Resizing(config.CARDIO_IMG_SIZE, config.CARDIO_IMG_SIZE),
            data_augmentation,
            base_model,
            GlobalAveragePooling2D(),
            Dense(config.CARDIO_DENSE_UNITS, activation='relu'),
            Dropout(config.CARDIO_DROPOUT),
            Dense(num_classes, activation='softmax')
        ])
        
        logger.info("Model architecture created")
        model.summary(print_fn=logger.info)
        
        return model, base_model
    
    def train(self, plot_results: bool = True) -> None:
        """
        Train the cardio model
        
        Args:
            plot_results: Whether to plot training history
        """
        # Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data()
        
        # Calculate class weights
        class_weights_dict = self.calculate_class_weights(y_train)
        
        # Build model
        num_classes = y_train.shape[1]
        input_shape = X_train.shape[1:]
        self.model, base_model = self.build_model(input_shape, num_classes)
        
        # Compile model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=config.CARDIO_LEARNING_RATE_INITIAL
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True
        )
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-6
        )
        checkpoint = ModelCheckpoint(
            config.CARDIO_MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
        
        # Phase 1: Train top layers
        logger.info("=" * 50)
        logger.info("PHASE 1: Training top layers only")
        logger.info("=" * 50)
        
        history1 = self.model.fit(
            X_train, y_train,
            epochs=config.CARDIO_EPOCHS_INITIAL,
            batch_size=config.CARDIO_BATCH_SIZE,
            validation_data=(X_val, y_val),
            class_weight=class_weights_dict,
            callbacks=[early_stopping, reduce_lr, checkpoint],
            verbose=1
        )
        
        # Phase 2: Fine-tune model
        logger.info("=" * 50)
        logger.info("PHASE 2: Fine-tuning model")
        logger.info("=" * 50)
        
        base_model.trainable = True
        
        # Freeze early layers, fine-tune later layers
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=config.CARDIO_LEARNING_RATE_FINETUNE
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history2 = self.model.fit(
            X_train, y_train,
            epochs=config.CARDIO_EPOCHS_FINETUNE,
            batch_size=config.CARDIO_BATCH_SIZE,
            validation_data=(X_val, y_val),
            class_weight=class_weights_dict,
            callbacks=[early_stopping, reduce_lr, checkpoint],
            verbose=1
        )
        
        # Combine histories
        self.history = {}
        for key in ['loss', 'accuracy', 'val_loss', 'val_accuracy']:
            self.history[key] = (
                history1.history.get(key, []) + history2.history.get(key, [])
            )
        
        # Save final model
        self.model.save(config.CARDIO_MODEL_PATH)
        logger.info(f"Model saved to {config.CARDIO_MODEL_PATH}")
        
        # Evaluate
        self.evaluate(X_test, y_test, plot_results=plot_results)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, plot_results: bool = True) -> None:
        """
        Evaluate model on test data
        
        Args:
            X_test: Test features
            y_test: Test labels
            plot_results: Whether to plot results
        """
        logger.info("=" * 50)
        logger.info("EVALUATION ON TEST SET")
        logger.info("=" * 50)
        
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        logger.info(f'Test Accuracy: {test_acc:.4f}')
        logger.info(f'Test Loss: {test_loss:.4f}')
        
        # Predictions
        y_pred_probs = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Classification report
        logger.info("\nClassification Report:")
        report = classification_report(
            y_true, y_pred,
            target_names=self.label_encoder.classes_
        )
        logger.info("\n" + report)
        
        if plot_results:
            self.plot_results(y_true, y_pred)
    
    def plot_results(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Plot training history and confusion matrix"""
        # Training history
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        axes[0].plot(self.history['accuracy'], label='Train Accuracy')
        axes[0].plot(self.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Cardio Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Loss
        axes[1].plot(self.history['loss'], label='Train Loss')
        axes[1].plot(self.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Cardio Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.MODELS_DIR, 'cardio_training_history.png'))
        plt.show()
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.label_encoder.classes_,
            yticklabels=self.label_encoder.classes_
        )
        plt.title('Cardio Model Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(config.MODELS_DIR, 'cardio_confusion_matrix.png'))
        plt.show()


def main():
    """Main function for standalone execution"""
    trainer = CardioModelTrainer()
    trainer.train(plot_results=True)


if __name__ == '__main__':
    main()
