"""
Plant Disease Identification System using CNN
Main implementation file for training and inference
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import cv2
import os
from typing import Tuple, List, Dict, Any

class PlantDiseaseClassifier:
    """
    A comprehensive plant disease classification system using CNN
    """
    
    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 3), 
                 num_classes: int = 38):
        """
        Initialize the classifier
        
        Args:
            input_shape: Input image dimensions (height, width, channels)
            num_classes: Number of disease categories
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.class_names = None
        self.history = None
        
    def create_cnn_model(self) -> keras.Model:
        """
        Create a CNN model for plant disease classification
        
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                         input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Classification Head
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def load_data(self, data_dir: str, img_size: Tuple[int, int] = (224, 224), 
                  batch_size: int = 32, validation_split: float = 0.2) -> Tuple[keras.preprocessing.image.DirectoryIterator, keras.preprocessing.image.DirectoryIterator]:
        """
        Load and preprocess the plant disease dataset
        
        Args:
            data_dir: Path to the dataset directory
            img_size: Target image size for resizing
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        # Data augmentation and preprocessing
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # Training data generator
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation data generator
        validation_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        # Store class names for later use
        self.class_names = list(train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)
        
        return train_generator, validation_generator
    
    def train_model(self, train_generator: keras.preprocessing.image.DirectoryIterator,
                   validation_generator: keras.preprocessing.image.DirectoryIterator,
                   epochs: int = 50, patience: int = 10) -> keras.callbacks.History:
        """
        Train the CNN model
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Maximum number of training epochs
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        if self.model is None:
            self.create_cnn_model()
        
        # Callbacks for training
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'best_plant_disease_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def plot_training_history(self, save_path: str = None) -> None:
        """
        Plot training and validation accuracy/loss curves
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if self.history is None:
            print("No training history available. Please train the model first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy Plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # Loss Plot
        ax2.plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        ax2.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def predict_disease(self, image_path: str, confidence_threshold: float = 0.5) -> Tuple[str, float]:
        """
        Predict disease from a single image
        
        Args:
            image_path: Path to the image file
            confidence_threshold: Minimum confidence threshold for prediction
            
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded. Please train or load a model first.")
        
        # Load and preprocess image
        img = keras.preprocessing.image.load_img(
            image_path, 
            target_size=(self.input_shape[0], self.input_shape[1])
        )
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        if confidence < confidence_threshold:
            return "Unknown/Low Confidence", confidence
        
        predicted_class = self.class_names[predicted_class_idx] if self.class_names else f"Class_{predicted_class_idx}"
        
        return predicted_class, confidence
    
    def evaluate_model(self, test_generator: keras.preprocessing.image.DirectoryIterator) -> Dict[str, Any]:
        """
        Evaluate model performance on test data
        
        Args:
            test_generator: Test data generator
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded.")
        
        # Get predictions
        predictions = self.model.predict(test_generator, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_generator.classes
        
        # Calculate metrics
        accuracy = np.mean(predicted_classes == true_classes)
        
        # Classification report
        class_report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=self.class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        return {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': cm
        }
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, 
                            save_path: str = None, figsize: Tuple[int, int] = (12, 10)) -> None:
        """
        Plot confusion matrix
        
        Args:
            confusion_matrix: Confusion matrix array
            save_path: Path to save the plot (optional)
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        # Create heatmap
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names[:len(confusion_matrix)],
            yticklabels=self.class_names[:len(confusion_matrix)]
        )
        
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Please train a model first.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a pre-trained model
        
        Args:
            filepath: Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def get_model_summary(self) -> None:
        """
        Print model architecture summary
        """
        if self.model is None:
            print("No model available. Please create or load a model first.")
            return
        
        self.model.summary()


# Utility functions for standalone usage
def load_and_preprocess_data(data_dir: str, img_size: Tuple[int, int] = (224, 224), 
                           batch_size: int = 32) -> Tuple[keras.preprocessing.image.DirectoryIterator, keras.preprocessing.image.DirectoryIterator]:
    """
    Standalone function to load and preprocess data
    
    Args:
        data_dir: Path to dataset directory
        img_size: Target image size
        batch_size: Batch size
        
    Returns:
        Tuple of (train_generator, validation_generator)
    """
    classifier = PlantDiseaseClassifier()
    return classifier.load_data(data_dir, img_size, batch_size)


def create_cnn_model(input_shape: Tuple[int, int, int] = (224, 224, 3), 
                    num_classes: int = 38) -> keras.Model:
    """
    Standalone function to create CNN model
    
    Args:
        input_shape: Input image dimensions
        num_classes: Number of classes
        
    Returns:
        Compiled Keras model
    """
    classifier = PlantDiseaseClassifier(input_shape, num_classes)
    return classifier.create_cnn_model()


def predict_disease(model: keras.Model, image_path: str, 
                   class_names: List[str], confidence_threshold: float = 0.5) -> Tuple[str, float]:
    """
    Standalone function for disease prediction
    
    Args:
        model: Trained Keras model
        image_path: Path to image file
        class_names: List of class names
        confidence_threshold: Minimum confidence threshold
        
    Returns:
        Tuple of (predicted_class, confidence)
    """
    # Load and preprocess image
    img = keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    if confidence < confidence_threshold:
        return "Unknown/Low Confidence", confidence
    
    predicted_class = class_names[predicted_class_idx]
    
    return predicted_class, confidence


# Main execution example
if __name__ == "__main__":
    # Example usage
    print("Plant Disease Identification System")
    print("=" * 50)
    
    # Initialize classifier
    classifier = PlantDiseaseClassifier()
    
    # Example configuration
    DATA_DIR = "path/to/plantvillage/dataset"
    BATCH_SIZE = 32
    EPOCHS = 50
    
    print("\n1. Loading data...")
    try:
        train_gen, val_gen = classifier.load_data(DATA_DIR, batch_size=BATCH_SIZE)
        print(f"Data loaded successfully!")
        print(f"Classes found: {len(classifier.class_names)}")
        print(f"Training samples: {train_gen.samples}")
        print(f"Validation samples: {val_gen.samples}")
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please ensure the dataset path is correct and the dataset is properly structured.")
    
    print("\n2. Creating model...")
    model = classifier.create_cnn_model()
    classifier.get_model_summary()
    
    print("\n3. Training model...")
    print("Note: This will take several hours depending on your hardware.")
    # Uncomment the following lines to actually train the model:
    # history = classifier.train_model(train_gen, val_gen, epochs=EPOCHS)
    # classifier.plot_training_history()
    
    print("\n4. Saving model...")
    # classifier.save_model('plant_disease_model.h5')
    
    print("\nSetup complete! Uncomment the training lines to start training.")
    print("Refer to the documentation for detailed usage instructions.")
