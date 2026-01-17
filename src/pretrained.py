"""
Quick Start with Pre-trained FER Model
Use this to test the system before training your own model
"""

from fer import FER
import cv2
import numpy as np
from collections import deque

class QuickEmotionDetector:
    def __init__(self):
        """Initialize with pre-trained FER model"""
        print("Loading pre-trained model...")
        self.detector = FER(mtcnn=True)  # Uses MTCNN for better face detection
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        # Emotion colors
        self.emotion_colors = {
            'angry': (0, 0, 255),
            'disgust': (0, 128, 0),
            'fear': (128, 0, 128),
            'happy': (0, 255, 0),
            'sad': (255, 0, 0),
            'surprise': (0, 255, 255),
            'neutral': (128, 128, 128)
        }
        
        self.fps_buffer = deque(maxlen=30)
        
    def run_detection(self):
        """Run real-time detection with webcam"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open camera")
            return
        
        print("Starting detection... Press 'q' to quit")
        
        import time
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect emotions
            result = self.detector.detect_emotions(frame)
            
            # Draw results
            for face in result:
                # Get bounding box
                (x, y, w, h) = face["box"]
                
                # Get emotions
                emotions = face["emotions"]
                top_emotion = max(emotions, key=emotions.get)
                confidence = emotions[top_emotion] * 100
                
                # Draw rectangle
                color = self.emotion_colors.get(top_emotion, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Draw label
                label = f"{top_emotion}: {confidence:.1f}%"
                cv2.putText(
                    frame, label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2
                )
                
                # Draw emotion bars
                bar_y = y + h + 20
                for i, (emotion, score) in enumerate(sorted(emotions.items(), key=lambda x: x[1], reverse=True)):
                    bar_length = int(200 * score)
                    cv2.rectangle(
                        frame,
                        (x, bar_y + i*25),
                        (x + bar_length, bar_y + i*25 + 20),
                        self.emotion_colors.get(emotion, (255, 255, 255)),
                        -1
                    )
                    cv2.putText(
                        frame,
                        f"{emotion}: {score*100:.0f}%",
                        (x + 210, bar_y + i*25 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1
                    )
            
            # Calculate FPS
            fps = 1 / (time.time() - start_time)
            self.fps_buffer.append(fps)
            avg_fps = np.mean(self.fps_buffer)
            
            cv2.putText(
                frame, f"FPS: {avg_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )
            
            cv2.imshow('Emotion Detection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = QuickEmotionDetector()
    detector.run_detection()