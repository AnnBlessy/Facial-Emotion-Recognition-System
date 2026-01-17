"""
Flask Web Dashboard for Emotion Detection
Complete backend with HTML template support
Run: python web_dashboard.py models/your_model.h5
"""

from flask import Flask, render_template, Response, jsonify, request, send_file
import cv2
import numpy as np
from tensorflow import keras
import json
from datetime import datetime
from collections import deque
import threading
import time
import os

app = Flask(__name__)

class EmotionDetector:
    def __init__(self, model_path):
        print(f"Loading model from: {model_path}")
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_colors = {
            'Angry': (0, 0, 255),
            'Disgust': (0, 128, 0),
            'Fear': (128, 0, 128),
            'Happy': (0, 255, 0),
            'Sad': (255, 0, 0),
            'Surprise': (0, 255, 255),
            'Neutral': (128, 128, 128)
        }
        
        self.is_running = False
        self.cap = None
        self.current_emotion = "---"
        self.current_confidence = 0
        self.emotion_history = deque(maxlen=500)
        self.emotion_counts = {e: 0 for e in self.emotions}
        self.frame_count = 0
        self.fps = 0
        self.last_time = time.time()
        
    def predict_emotion(self, face_img):
        """Predict emotion from face image"""
        face_resized = cv2.resize(face_img, (48, 48))
        face_normalized = face_resized.astype('float32') / 255.0
        face_input = face_normalized.reshape(1, 48, 48, 1)
        
        predictions = self.model.predict(face_input, verbose=0)[0]
        emotion_idx = np.argmax(predictions)
        
        return self.emotions[emotion_idx], predictions[emotion_idx] * 100, predictions
    
    def generate_frames(self):
        """Generate video frames with emotion detection"""
        self.cap = cv2.VideoCapture(0)
        self.is_running = True
        
        if not self.cap.isOpened():
            print("ERROR: Cannot open camera!")
            return
        
        print("Camera opened successfully. Starting detection...")
        
        while self.is_running:
            success, frame = self.cap.read()
            if not success:
                print("Failed to read frame")
                break
            
            # Calculate FPS
            current_time = time.time()
            self.fps = 1 / (current_time - self.last_time) if (current_time - self.last_time) > 0 else 0
            self.last_time = current_time
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )
            
            # Process each face
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                emotion, confidence, probs = self.predict_emotion(face_roi)
                
                # Update stats
                self.current_emotion = emotion
                self.current_confidence = confidence
                self.emotion_history.append({
                    'emotion': emotion,
                    'confidence': confidence,
                    'timestamp': time.time()
                })
                self.emotion_counts[emotion] += 1
                self.frame_count += 1
                
                # Draw bounding box
                color = self.emotion_colors.get(emotion, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                
                # Draw emotion label with background
                label = f"{emotion}: {confidence:.1f}%"
                (text_width, text_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
                )
                
                cv2.rectangle(frame, (x, y - text_height - 10), 
                            (x + text_width, y), color, -1)
                cv2.putText(frame, label, (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                
                # Draw small probability bars
                bar_height = 8
                bar_y_start = y + h + 10
                for i, (em, prob) in enumerate(zip(self.emotions, probs)):
                    bar_width = int((w * prob))
                    bar_y = bar_y_start + (i * (bar_height + 2))
                    
                    # Draw background
                    cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + bar_height),
                                (50, 50, 50), -1)
                    
                    # Draw filled portion
                    if bar_width > 0:
                        cv2.rectangle(frame, (x, bar_y), 
                                    (x + bar_width, bar_y + bar_height),
                                    self.emotion_colors[em], -1)
            
            # Add FPS counter
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Add detection count
            cv2.putText(frame, f"Detections: {self.frame_count}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame, 
                                      [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.01)  # Small delay to prevent overwhelming
    
    def stop(self):
        """Stop detection and release camera"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        print("Detection stopped")

# Global detector instance
detector = None

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    global detector
    if detector:
        return Response(detector.generate_frames(),
                       mimetype='multipart/x-mixed-replace; boundary=frame')
    return Response("Detector not initialized", status=500)

@app.route('/stats')
def get_stats():
    """Get current statistics"""
    global detector
    if not detector:
        return jsonify({'error': 'No detector initialized'}), 500
    
    total = sum(detector.emotion_counts.values())
    
    stats = {
        'current_emotion': detector.current_emotion,
        'current_confidence': round(detector.current_confidence, 2),
        'emotion_counts': detector.emotion_counts,
        'emotion_percentages': {
            e: round((count/total*100) if total > 0 else 0, 2)
            for e, count in detector.emotion_counts.items()
        },
        'total_detections': total,
        'fps': round(detector.fps, 1)
    }
    
    return jsonify(stats)

@app.route('/history')
def get_history():
    """Get emotion history"""
    global detector
    if not detector:
        return jsonify([])
    
    return jsonify(list(detector.emotion_history))

@app.route('/clear', methods=['POST'])
def clear_data():
    """Clear all statistics"""
    global detector
    if detector:
        detector.emotion_history.clear()
        detector.emotion_counts = {e: 0 for e in detector.emotions}
        detector.frame_count = 0
        print("Data cleared")
    return jsonify({'status': 'cleared'})

@app.route('/stop', methods=['POST'])
def stop_detection():
    """Stop the detection"""
    global detector
    if detector:
        detector.stop()
    return jsonify({'status': 'stopped'})

def create_templates_folder():
    """Create templates folder if it doesn't exist"""
    os.makedirs('templates', exist_ok=True)
    print("✓ Templates folder ready")

def print_instructions():
    """Print startup instructions"""
    print("\n" + "="*70)
    print("🎭 EMOTION DETECTION WEB DASHBOARD")
    print("="*70)
    print("\n✓ Server is running!")
    print("\n📱 Access the dashboard from:")
    print("   • This computer:    http://localhost:5000")
    print("   • Same network:     http://YOUR_IP:5000")
    print("\n💡 To find your IP address:")
    print("   • Windows: Run 'ipconfig' in Command Prompt")
    print("   • Mac/Linux: Run 'ifconfig' in Terminal")
    print("\n⌨️  Press Ctrl+C to stop the server")
    print("="*70 + "\n")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("\n❌ ERROR: Model path not provided")
        print("\nUsage:")
        print("  python web_dashboard.py <model_path>")
        print("\nExample:")
        print("  python web_dashboard.py models/emotion_cnn_best.h5")
        print("\n")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\n❌ ERROR: Model file not found: {model_path}")
        print("\nPlease check the path and try again.\n")
        sys.exit(1)
    
    # Create templates folder
    create_templates_folder()
    
    # Initialize detector
    print("\n🔄 Initializing emotion detector...")
    detector = EmotionDetector(model_path)
    
    # Print instructions
    print_instructions()
    
    # Run Flask app
    try:
        app.run(
            debug=False,
            host='0.0.0.0',
            port=5000,
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down server...")
        if detector:
            detector.stop()
        print("✓ Server stopped successfully\n")