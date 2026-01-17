"""
Real-time Emotion Detection from Webcam
"""

import os
import cv2
import numpy as np
from tensorflow import keras
from collections import deque
import time

class RealtimeEmotionDetector:
    def __init__(self, model_path, emotions=None):
        """
        Initialize real-time detector
        
        Args:
            model_path: Path to trained model
            emotions: List of emotion labels
        """
        self.model = keras.models.load_model(model_path)
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Load Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Emotion color mapping for visualization
        self.emotion_colors = {
            'Angry': (0, 0, 255),      # Red
            'Disgust': (0, 128, 0),    # Dark Green
            'Fear': (128, 0, 128),     # Purple
            'Happy': (0, 255, 0),      # Green
            'Sad': (255, 0, 0),        # Blue
            'Surprise': (0, 255, 255), # Yellow
            'Neutral': (128, 128, 128) # Gray
        }
        
        # For smoothing predictions
        self.prediction_buffer = deque(maxlen=10)
        
        # FPS calculation
        self.fps_buffer = deque(maxlen=30)
        
    def preprocess_face(self, face_img):
        """
        Preprocess face image for model prediction
        
        Args:
            face_img: Face region from frame
            
        Returns:
            Preprocessed image ready for model
        """
        # Convert to grayscale if needed
        if len(face_img.shape) == 3:
            face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_img
        
        # Resize to model input size
        face_resized = cv2.resize(face_gray, (48, 48))
        
        # Normalize
        face_normalized = face_resized.astype('float32') / 255.0
        
        # Reshape for model
        face_input = face_normalized.reshape(1, 48, 48, 1)
        
        return face_input
    
    def predict_emotion(self, face_img, use_smoothing=True):
        """
        Predict emotion from face image
        
        Args:
            face_img: Face region
            use_smoothing: Whether to use temporal smoothing
            
        Returns:
            emotion_label, confidence, all_probabilities
        """
        # Preprocess
        face_input = self.preprocess_face(face_img)
        
        # Predict
        predictions = self.model.predict(face_input, verbose=0)[0]
        
        if use_smoothing:
            # Add to buffer
            self.prediction_buffer.append(predictions)
            
            # Average predictions
            if len(self.prediction_buffer) > 0:
                predictions = np.mean(self.prediction_buffer, axis=0)
        
        # Get emotion
        emotion_idx = np.argmax(predictions)
        emotion_label = self.emotions[emotion_idx]
        confidence = predictions[emotion_idx] * 100
        
        return emotion_label, confidence, predictions
    
    def draw_results(self, frame, x, y, w, h, emotion, confidence, probabilities):
        """
        Draw detection results on frame
        
        Args:
            frame: Video frame
            x, y, w, h: Face bounding box coordinates
            emotion: Detected emotion
            confidence: Prediction confidence
            probabilities: All emotion probabilities
        """
        # Get color for emotion
        color = self.emotion_colors.get(emotion, (255, 255, 255))
        
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Prepare text
        label = f"{emotion}: {confidence:.1f}%"
        
        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        
        # Draw background for text
        cv2.rectangle(
            frame,
            (x, y - text_height - 10),
            (x + text_width, y),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        # Draw probability bars
        bar_x = x
        bar_y = y + h + 10
        bar_width = w
        bar_height = 15
        
        for i, (em, prob) in enumerate(zip(self.emotions, probabilities)):
            # Calculate bar length
            bar_length = int(bar_width * prob)
            
            # Draw background
            cv2.rectangle(
                frame,
                (bar_x, bar_y + i * (bar_height + 5)),
                (bar_x + bar_width, bar_y + i * (bar_height + 5) + bar_height),
                (50, 50, 50),
                -1
            )
            
            # Draw filled bar
            if bar_length > 0:
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y + i * (bar_height + 5)),
                    (bar_x + bar_length, bar_y + i * (bar_height + 5) + bar_height),
                    self.emotion_colors.get(em, (255, 255, 255)),
                    -1
                )
            
            # Draw label
            cv2.putText(
                frame,
                f"{em}: {prob*100:.0f}%",
                (bar_x + bar_width + 10, bar_y + i * (bar_height + 5) + bar_height - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
    
    def run_detection(self, camera_index=0, show_probabilities=True):
        """
        Run real-time emotion detection
        
        Args:
            camera_index: Camera device index
            show_probabilities: Whether to show probability bars
        """
        # Open webcam
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return
        
        print("Starting emotion detection...")
        print("Press 'q' to quit")
        print("Press 's' to take screenshot")
        
        screenshot_count = 0
        
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Cannot read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(50, 50)
            )
            
            # Process each face
            for (x, y, w, h) in faces:
                # Extract face region
                face_roi = gray[y:y+h, x:x+w]
                
                # Predict emotion
                emotion, confidence, probabilities = self.predict_emotion(face_roi)
                
                # Draw results
                if show_probabilities:
                    self.draw_results(frame, x, y, w, h, emotion, confidence, probabilities)
                else:
                    # Simple rectangle and label
                    color = self.emotion_colors.get(emotion, (255, 255, 255))
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(
                        frame,
                        f"{emotion}: {confidence:.1f}%",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2
                    )
            
            # Calculate FPS
            elapsed_time = time.time() - start_time
            fps = 1 / elapsed_time if elapsed_time > 0 else 0
            self.fps_buffer.append(fps)
            avg_fps = np.mean(self.fps_buffer)
            
            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {avg_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            
            # Display instructions
            cv2.putText(
                frame,
                "Press 'q' to quit | 's' for screenshot",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )
            
            # Show frame
            cv2.imshow('Emotion Detection', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_count += 1
                screenshot_dir = os.path.join('..', 'data')
                os.makedirs(screenshot_dir, exist_ok=True)
                filename = os.path.join(screenshot_dir, f'screenshot_{screenshot_count}.jpg')
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        print("\nDetection stopped")

# Usage Example
if __name__ == "__main__":
    # Initialize detector
    detector = RealtimeEmotionDetector(os.path.join('..', 'models', 'emotion_cnn_best.h5'))
    
    # Run detection
    detector.run_detection(camera_index=0, show_probabilities=True)