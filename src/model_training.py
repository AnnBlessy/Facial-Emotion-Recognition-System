"""
Emotion Recognition Model Training
Uses transfer learning with MobileNetV2 and custom CNN architecture
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Enable GPU memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

class EmotionRecognitionModel:
    def __init__(self, img_size=(48, 48), num_classes=7):
        """
        Initialize model builder
        
        Args:
            img_size: Input image size
            num_classes: Number of emotion classes
        """
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        
    def build_custom_cnn(self):
        """
        Build custom CNN architecture optimized for emotion recognition
        Fast training, good accuracy
        """
        model = models.Sequential([
            # Block 1
            layers.Conv2D(64, (3, 3), padding='same', input_shape=(*self.img_size, 1)),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(512, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(512, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            
            # Classifier
            layers.Flatten(),
            layers.Dense(512),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.5),
            layers.Dense(256),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return model
    
    def build_mobilenet_transfer(self):
        """
        Build model using MobileNetV2 transfer learning
        Faster convergence, better for limited data
        """
        # Convert grayscale to RGB (MobileNetV2 expects 3 channels)
        inputs = layers.Input(shape=(*self.img_size, 1))
        x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
        
        # Load MobileNetV2 without top layers
        base_model = MobileNetV2(
            input_shape=(*self.img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        self.model = model
        self.base_model = base_model
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model with optimizer and loss function"""
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
    def train(self, train_generator, validation_generator, epochs=50, model_name='emotion_model'):
        """
        Train the model
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            model_name: Name for saving model
            
        Returns:
            Training history
        """
        # Create models directory
        models_dir = os.path.join('..', 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        # Callbacks
        callbacks = [
            ModelCheckpoint(
                os.path.join(models_dir, f'{model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        history = self.model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        final_model_path = os.path.join(models_dir, f'{model_name}_final.h5')
        self.model.save(final_model_path)
        print(f"\nModel saved as '{final_model_path}'")
        
        return history
    
    def fine_tune_mobilenet(self, train_generator, validation_generator, 
                           fine_tune_epochs=20, fine_tune_at=100):
        """
        Fine-tune the MobileNetV2 base model (optional second training phase)
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            fine_tune_epochs: Number of fine-tuning epochs
            fine_tune_at: Layer number to start fine-tuning from
        """
        # Unfreeze base model layers
        self.base_model.trainable = True
        
        # Freeze all layers before fine_tune_at
        for layer in self.base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.compile_model(learning_rate=1e-5)
        
        print(f"\nFine-tuning {len(self.base_model.layers) - fine_tune_at} layers...")
        
        # Continue training
        history_fine = self.model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=fine_tune_epochs,
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
            ],
            verbose=1
        )
        
        # Save fine-tuned model
        finetuned_path = os.path.join('..', 'models', 'emotion_model_finetuned.h5')
        self.model.save(finetuned_path)
        print("Fine-tuned model saved!")
        
        return history_fine
    
    def plot_training_history(self, history, save_path=None):
        """Plot and save training history"""
        if save_path is None:
            save_path = os.path.join('..', 'data', 'training_history.png')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        ax1.plot(history.history['accuracy'], label='Train Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(history.history['loss'], label='Train Loss')
        ax2.plot(history.history['val_loss'], label='Val Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Training history saved as '{save_path}'")
        plt.close()

# Usage Example
if __name__ == "__main__":
    # Load preprocessed data
    X_train = np.load(os.path.join('..', 'data', 'X_train.npy'))
    y_train = np.load(os.path.join('..', 'data', 'y_train.npy'))
    
    from data_preprocessing import EmotionDataPreprocessor
    
    preprocessor = EmotionDataPreprocessor(data_dir=os.path.join('..', 'data', 'FER13'))
    train_gen, val_gen = preprocessor.create_data_generators(X_train, y_train, batch_size=64)
    
    # Build and train model
    print("Building model...")
    emotion_model = EmotionRecognitionModel()
    
    # Choose one:
    # Option 1: Custom CNN (recommended for 10-15 days)
    emotion_model.build_custom_cnn()
    
    # Option 2: MobileNetV2 Transfer Learning (for better accuracy)
    # emotion_model.build_mobilenet_transfer()
    
    emotion_model.compile_model(learning_rate=0.001)
    
    # Display model summary
    emotion_model.model.summary()
    
    # Train model
    print("\nStarting training...")
    history = emotion_model.train(
        train_gen, 
        val_gen, 
        epochs=30,
        model_name='emotion_cnn'
    )
    
    # Plot results
    emotion_model.plot_training_history(history)
    
    print("\nTraining complete!")