"""
Data Preprocessing for Facial Emotion Recognition
Handles image loading, augmentation, and preparation for training
"""

import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class EmotionDataPreprocessor:
    def __init__(self, data_dir, img_size=(48, 48)):
        """
        Initialize preprocessor
        
        Args:
            data_dir: Path to dataset directory
            img_size: Target image size (height, width)
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
    def load_fer2013_from_folders(self):
        """
        Load FER2013 dataset from train/test folder structure
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("Loading dataset from folders...")
        
        train_dir = os.path.join(self.data_dir, 'train')
        test_dir = os.path.join(self.data_dir, 'test')
        
        X_train, y_train = self._load_images_from_directory(train_dir)
        X_test, y_test = self._load_images_from_directory(test_dir)
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def _load_images_from_directory(self, directory):
        """Helper function to load images from directory structure"""
        images = []
        labels = []
        
        for emotion_idx, emotion in enumerate(self.emotions):
            emotion_dir = os.path.join(directory, emotion)
            if not os.path.exists(emotion_dir):
                print(f"Warning: {emotion_dir} not found")
                continue
                
            print(f"Loading {emotion} images...")
            for img_name in os.listdir(emotion_dir):
                img_path = os.path.join(emotion_dir, img_name)
                
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.img_size)
                        images.append(img)
                        labels.append(emotion_idx)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    
        return np.array(images), np.array(labels)
    
    def normalize_data(self, X_train, X_test):
        """
        Normalize pixel values to [0, 1] range
        
        Args:
            X_train: Training images
            X_test: Testing images
            
        Returns:
            Normalized X_train, X_test
        """
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension)
        X_train = X_train.reshape(X_train.shape[0], self.img_size[0], self.img_size[1], 1)
        X_test = X_test.reshape(X_test.shape[0], self.img_size[0], self.img_size[1], 1)
        
        return X_train, X_test
    
    def create_data_generators(self, X_train, y_train, batch_size=64):
        """
        Create data augmentation generators for training
        
        Args:
            X_train: Training images
            y_train: Training labels
            batch_size: Batch size for training
            
        Returns:
            train_generator, validation_generator
        """
        # Split training data for validation
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            horizontal_flip=True,
            zoom_range=0.15,
            shear_range=0.15,
            fill_mode='nearest'
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            X_train_split, y_train_split,
            batch_size=batch_size,
            shuffle=True
        )
        
        validation_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=batch_size,
            shuffle=False
        )
        
        return train_generator, validation_generator
    
    def visualize_samples(self, X, y, num_samples=10):
        """Visualize random samples from dataset"""
        plt.figure(figsize=(15, 3))
        indices = np.random.choice(len(X), num_samples, replace=False)
        
        for i, idx in enumerate(indices):
            plt.subplot(2, 5, i + 1)
            plt.imshow(X[idx].reshape(self.img_size), cmap='gray')
            plt.title(self.emotions[y[idx]])
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_images.png')
        print("Sample images saved as 'sample_images.png'")
        plt.close()

# Usage Example
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = EmotionDataPreprocessor(data_dir=os.path.join('..', 'data', 'FER13'))
    
    # Load dataset
    X_train, X_test, y_train, y_test = preprocessor.load_fer2013_from_folders()
    
    # Visualize samples
    preprocessor.visualize_samples(X_train, y_train)
    
    # Normalize data
    X_train, X_test = preprocessor.normalize_data(X_train, X_test)
    
    # Create data generators
    train_gen, val_gen = preprocessor.create_data_generators(X_train, y_train)
    
    # Save preprocessed data
    np.save(os.path.join('..', 'data', 'X_train.npy'), X_train)
    np.save(os.path.join('..', 'data', 'X_test.npy'), X_test)
    np.save(os.path.join('..', 'data', 'y_train.npy'), y_train)
    np.save(os.path.join('..', 'data', 'y_test.npy'), y_test)
    
    print("\nData preprocessing complete!")
    print(f"Training shape: {X_train.shape}")
    print(f"Testing shape: {X_test.shape}")