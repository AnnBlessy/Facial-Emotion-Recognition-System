"""
Complete Emotion Detection Dashboard with Visual Reports
Features: Live detection, recording, analytics, and report generation
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import time
from datetime import datetime
from collections import deque, Counter
import json

class EmotionDetectionDashboard:
    def __init__(self, root, model_path):
        self.root = root
        self.root.title("Emotion Detection Dashboard")
        self.root.geometry("1400x900")
        self.root.configure(bg='#2c3e50')
        
        # Load model
        print("Loading model...")
        self.model = keras.models.load_model(model_path)
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Configuration
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_colors = {
            'Angry': '#e74c3c',
            'Disgust': '#27ae60',
            'Fear': '#9b59b6',
            'Happy': '#2ecc71',
            'Sad': '#3498db',
            'Surprise': '#f39c12',
            'Neutral': '#95a5a6'
        }
        
        # State variables
        self.is_running = False
        self.is_recording = False
        self.cap = None
        self.current_frame = None
        self.record_start_time = None
        
        # Analytics data
        self.emotion_history = deque(maxlen=1000)
        self.emotion_timestamps = deque(maxlen=1000)
        self.emotion_counts = {emotion: 0 for emotion in self.emotions}
        self.session_data = []
        
        # Create UI
        self.create_ui()
        
    def create_ui(self):
        """Create the main UI layout"""
        
        # Title Bar
        title_frame = tk.Frame(self.root, bg='#34495e', height=60)
        title_frame.pack(fill='x', pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🎭 Facial Emotion Recognition System",
            font=('Arial', 24, 'bold'),
            bg='#34495e',
            fg='white'
        )
        title_label.pack(pady=10)
        
        # Main container
        main_container = tk.Frame(self.root, bg='#2c3e50')
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Left Panel - Video Feed
        left_panel = tk.Frame(main_container, bg='#34495e', width=700)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Video frame
        video_label = tk.Label(left_panel, text="VIDEO FEED", font=('Arial', 12, 'bold'),
                              bg='#34495e', fg='white')
        video_label.pack(pady=5)
        
        self.video_canvas = tk.Label(left_panel, bg='black')
        self.video_canvas.pack(pady=10, padx=10)
        
        # Control buttons
        control_frame = tk.Frame(left_panel, bg='#34495e')
        control_frame.pack(pady=10)
        
        self.start_btn = tk.Button(
            control_frame,
            text="▶ Start Detection",
            command=self.start_detection,
            bg='#27ae60',
            fg='white',
            font=('Arial', 12, 'bold'),
            width=15,
            height=2,
            cursor='hand2'
        )
        self.start_btn.grid(row=0, column=0, padx=5)
        
        self.stop_btn = tk.Button(
            control_frame,
            text="⏸ Stop Detection",
            command=self.stop_detection,
            bg='#e74c3c',
            fg='white',
            font=('Arial', 12, 'bold'),
            width=15,
            height=2,
            state='disabled',
            cursor='hand2'
        )
        self.stop_btn.grid(row=0, column=1, padx=5)
        
        self.record_btn = tk.Button(
            control_frame,
            text="⏺ Start Recording",
            command=self.toggle_recording,
            bg='#e67e22',
            fg='white',
            font=('Arial', 12, 'bold'),
            width=15,
            height=2,
            cursor='hand2'
        )
        self.record_btn.grid(row=0, column=2, padx=5)
        
        # Screenshot button
        screenshot_btn = tk.Button(
            control_frame,
            text="📷 Screenshot",
            command=self.take_screenshot,
            bg='#3498db',
            fg='white',
            font=('Arial', 10),
            width=15,
            cursor='hand2'
        )
        screenshot_btn.grid(row=1, column=0, pady=5, padx=5)
        
        # Report button
        report_btn = tk.Button(
            control_frame,
            text="📊 Generate Report",
            command=self.generate_report,
            bg='#9b59b6',
            fg='white',
            font=('Arial', 10),
            width=15,
            cursor='hand2'
        )
        report_btn.grid(row=1, column=1, pady=5, padx=5)
        
        # Clear data button
        clear_btn = tk.Button(
            control_frame,
            text="🗑 Clear Data",
            command=self.clear_analytics,
            bg='#c0392b',
            fg='white',
            font=('Arial', 10),
            width=15,
            cursor='hand2'
        )
        clear_btn.grid(row=1, column=2, pady=5, padx=5)
        
        # Status bar
        self.status_label = tk.Label(
            left_panel,
            text="Status: Ready",
            font=('Arial', 10),
            bg='#34495e',
            fg='#ecf0f1'
        )
        self.status_label.pack(pady=5)
        
        # Right Panel - Analytics
        right_panel = tk.Frame(main_container, bg='#34495e', width=600)
        right_panel.pack(side='right', fill='both', expand=True)
        
        # Current Emotion Display
        emotion_display_frame = tk.Frame(right_panel, bg='#2c3e50')
        emotion_display_frame.pack(pady=10, padx=10, fill='x')
        
        tk.Label(
            emotion_display_frame,
            text="Current Emotion",
            font=('Arial', 14, 'bold'),
            bg='#2c3e50',
            fg='white'
        ).pack()
        
        self.current_emotion_label = tk.Label(
            emotion_display_frame,
            text="---",
            font=('Arial', 36, 'bold'),
            bg='#2c3e50',
            fg='#ecf0f1'
        )
        self.current_emotion_label.pack(pady=10)
        
        self.confidence_label = tk.Label(
            emotion_display_frame,
            text="Confidence: ---%",
            font=('Arial', 12),
            bg='#2c3e50',
            fg='#bdc3c7'
        )
        self.confidence_label.pack()
        
        # Notebook for tabs
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Tab 1: Real-time Chart
        self.chart_tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.chart_tab, text='📈 Live Chart')
        
        # Tab 2: Statistics
        self.stats_tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.stats_tab, text='📊 Statistics')
        
        # Tab 3: Timeline
        self.timeline_tab = tk.Frame(self.notebook, bg='white')
        self.notebook.add(self.timeline_tab, text='⏱ Timeline')
        
        # Create charts
        self.create_charts()
        
    def create_charts(self):
        """Create matplotlib charts"""
        
        # Real-time bar chart
        self.fig_bar = Figure(figsize=(6, 4), dpi=80, facecolor='white')
        self.ax_bar = self.fig_bar.add_subplot(111)
        self.canvas_bar = FigureCanvasTkAgg(self.fig_bar, self.chart_tab)
        self.canvas_bar.get_tk_widget().pack(fill='both', expand=True)
        
        # Statistics pie chart
        self.fig_pie = Figure(figsize=(6, 4), dpi=80, facecolor='white')
        self.ax_pie = self.fig_pie.add_subplot(111)
        self.canvas_pie = FigureCanvasTkAgg(self.fig_pie, self.stats_tab)
        self.canvas_pie.get_tk_widget().pack(fill='both', expand=True)
        
        # Timeline chart
        self.fig_timeline = Figure(figsize=(6, 4), dpi=80, facecolor='white')
        self.ax_timeline = self.fig_timeline.add_subplot(111)
        self.canvas_timeline = FigureCanvasTkAgg(self.fig_timeline, self.timeline_tab)
        self.canvas_timeline.get_tk_widget().pack(fill='both', expand=True)
        
    def start_detection(self):
        """Start webcam detection"""
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera")
            return
        
        self.is_running = True
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')
        self.status_label.config(text="Status: Running", fg='#2ecc71')
        
        # Start detection thread
        threading.Thread(target=self.detection_loop, daemon=True).start()
        
    def stop_detection(self):
        """Stop webcam detection"""
        self.is_running = False
        self.is_recording = False
        
        if self.cap:
            self.cap.release()
        
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.record_btn.config(text="⏺ Start Recording")
        self.status_label.config(text="Status: Stopped", fg='#e74c3c')
        
    def toggle_recording(self):
        """Toggle session recording"""
        if not self.is_running:
            messagebox.showwarning("Warning", "Start detection first!")
            return
        
        self.is_recording = not self.is_recording
        
        if self.is_recording:
            self.record_start_time = time.time()
            self.record_btn.config(text="⏹ Stop Recording", bg='#c0392b')
            self.status_label.config(text="Status: Recording...", fg='#e74c3c')
        else:
            duration = time.time() - self.record_start_time
            self.save_session_data(duration)
            self.record_btn.config(text="⏺ Start Recording", bg='#e67e22')
            self.status_label.config(text="Status: Running", fg='#2ecc71')
            
    def detection_loop(self):
        """Main detection loop"""
        while self.is_running:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            self.current_frame = frame.copy()
            
            # Detect emotions
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            dominant_emotion = None
            dominant_confidence = 0
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                emotion, confidence, probs = self.predict_emotion(face_roi)
                
                if confidence > dominant_confidence:
                    dominant_emotion = emotion
                    dominant_confidence = confidence
                
                # Draw on frame
                color_bgr = self.hex_to_bgr(self.emotion_colors[emotion])
                cv2.rectangle(frame, (x, y), (x+w, y+h), color_bgr, 3)
                
                label = f"{emotion}: {confidence:.1f}%"
                cv2.putText(frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)
            
            # Update analytics
            if dominant_emotion and self.is_recording:
                self.emotion_history.append(dominant_emotion)
                self.emotion_timestamps.append(time.time())
                self.emotion_counts[dominant_emotion] += 1
                
                # Update UI
                self.root.after(0, self.update_ui, dominant_emotion, dominant_confidence)
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image=img)
            
            self.video_canvas.config(image=photo)
            self.video_canvas.image = photo
            
            time.sleep(0.03)
    
    def predict_emotion(self, face_img):
        """Predict emotion from face"""
        face_resized = cv2.resize(face_img, (48, 48))
        face_normalized = face_resized.astype('float32') / 255.0
        face_input = face_normalized.reshape(1, 48, 48, 1)
        
        predictions = self.model.predict(face_input, verbose=0)[0]
        emotion_idx = np.argmax(predictions)
        
        return self.emotions[emotion_idx], predictions[emotion_idx] * 100, predictions
    
    def update_ui(self, emotion, confidence):
        """Update UI elements"""
        # Update current emotion
        self.current_emotion_label.config(
            text=emotion,
            fg=self.emotion_colors[emotion]
        )
        self.confidence_label.config(text=f"Confidence: {confidence:.1f}%")
        
        # Update charts
        self.update_charts()
    
    def update_charts(self):
        """Update all charts"""
        if len(self.emotion_history) == 0:
            return
        
        # Bar chart - Current probabilities
        recent_emotions = list(self.emotion_history)[-10:]
        emotion_probs = {emotion: recent_emotions.count(emotion)/len(recent_emotions) 
                        for emotion in self.emotions}
        
        self.ax_bar.clear()
        colors = [self.emotion_colors[e] for e in self.emotions]
        bars = self.ax_bar.bar(self.emotions, 
                               [emotion_probs[e]*100 for e in self.emotions],
                               color=colors, alpha=0.7, edgecolor='black')
        self.ax_bar.set_ylabel('Percentage (%)', fontweight='bold')
        self.ax_bar.set_title('Recent Emotion Distribution (Last 10 frames)', 
                              fontweight='bold', pad=10)
        self.ax_bar.set_ylim(0, 100)
        self.ax_bar.grid(axis='y', alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            self.ax_bar.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.1f}%',
                            ha='center', va='bottom', fontsize=8)
        
        self.canvas_bar.draw()
        
        # Pie chart - Overall statistics
        if sum(self.emotion_counts.values()) > 0:
            self.ax_pie.clear()
            
            emotions_present = [e for e in self.emotions if self.emotion_counts[e] > 0]
            counts = [self.emotion_counts[e] for e in emotions_present]
            colors = [self.emotion_colors[e] for e in emotions_present]
            
            wedges, texts, autotexts = self.ax_pie.pie(
                counts,
                labels=emotions_present,
                colors=colors,
                autopct='%1.1f%%',
                startangle=90
            )
            
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            self.ax_pie.set_title('Overall Emotion Distribution', 
                                 fontweight='bold', pad=10)
            
            self.canvas_pie.draw()
        
        # Timeline chart
        if len(self.emotion_timestamps) > 10:
            self.ax_timeline.clear()
            
            # Convert to relative time
            start_time = self.emotion_timestamps[0]
            times = [(t - start_time) for t in self.emotion_timestamps]
            
            # Map emotions to numbers
            emotion_to_num = {e: i for i, e in enumerate(self.emotions)}
            emotion_nums = [emotion_to_num[e] for e in self.emotion_history]
            
            self.ax_timeline.plot(times, emotion_nums, marker='o', 
                                 markersize=3, linewidth=1, alpha=0.7)
            self.ax_timeline.set_yticks(range(len(self.emotions)))
            self.ax_timeline.set_yticklabels(self.emotions)
            self.ax_timeline.set_xlabel('Time (seconds)', fontweight='bold')
            self.ax_timeline.set_title('Emotion Timeline', fontweight='bold', pad=10)
            self.ax_timeline.grid(True, alpha=0.3)
            
            self.canvas_timeline.draw()
    
    def take_screenshot(self):
        """Save current frame"""
        if self.current_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, self.current_frame)
            messagebox.showinfo("Success", f"Screenshot saved as {filename}")
        else:
            messagebox.showwarning("Warning", "No frame to capture")
    
    def save_session_data(self, duration):
        """Save recording session data"""
        if len(self.emotion_history) == 0:
            messagebox.showwarning("Warning", "No data recorded")
            return
        
        session = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'duration': round(duration, 2),
            'emotion_counts': self.emotion_counts.copy(),
            'total_frames': len(self.emotion_history),
            'dominant_emotion': max(self.emotion_counts, key=self.emotion_counts.get)
        }
        
        self.session_data.append(session)
        
        messagebox.showinfo("Success", 
                          f"Session recorded!\nDuration: {duration:.1f}s\n"
                          f"Frames: {len(self.emotion_history)}")
    
    def generate_report(self):
        """Generate comprehensive report"""
        if len(self.emotion_history) == 0:
            messagebox.showwarning("Warning", "No data to generate report")
            return
        
        # Ask for save location
        filename = filedialog.asksaveasfilename(
            defaultextension=".html",
            filetypes=[("HTML files", "*.html"), ("All files", "*.*")],
            initialfile=f"emotion_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        )
        
        if not filename:
            return
        
        # Generate HTML report
        self.create_html_report(filename)
        
    def create_html_report(self, filename):
        """Create HTML report with charts"""
        
        total_frames = len(self.emotion_history)
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Emotion Detection Report</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                }}
                .container {{
                    background: white;
                    border-radius: 10px;
                    padding: 30px;
                    box-shadow: 0 10px 40px rgba(0,0,0,0.2);
                }}
                h1 {{
                    color: #2c3e50;
                    text-align: center;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }}
                .summary {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                    margin: 30px 0;
                }}
                .stat-box {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 20px;
                    border-radius: 10px;
                    text-align: center;
                }}
                .stat-value {{
                    font-size: 32px;
                    font-weight: bold;
                    margin: 10px 0;
                }}
                .emotion-bar {{
                    margin: 15px 0;
                    background: #ecf0f1;
                    border-radius: 5px;
                    overflow: hidden;
                }}
                .emotion-fill {{
                    height: 30px;
                    display: flex;
                    align-items: center;
                    padding-left: 10px;
                    color: white;
                    font-weight: bold;
                    transition: width 0.3s;
                }}
                .sessions {{
                    margin-top: 30px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-top: 20px;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background: #34495e;
                    color: white;
                }}
                tr:hover {{
                    background: #f5f5f5;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎭 Facial Emotion Recognition Report</h1>
                <p style="text-align: center; color: #7f8c8d;">
                    Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                </p>
                
                <div class="summary">
                    <div class="stat-box">
                        <div>Total Frames</div>
                        <div class="stat-value">{total_frames}</div>
                    </div>
                    <div class="stat-box">
                        <div>Dominant Emotion</div>
                        <div class="stat-value">
                            {max(self.emotion_counts, key=self.emotion_counts.get)}
                        </div>
                    </div>
                    <div class="stat-box">
                        <div>Sessions Recorded</div>
                        <div class="stat-value">{len(self.session_data)}</div>
                    </div>
                </div>
                
                <h2>Emotion Distribution</h2>
        """
        
        # Add emotion bars
        for emotion in self.emotions:
            count = self.emotion_counts[emotion]
            percentage = (count / total_frames * 100) if total_frames > 0 else 0
            color = self.emotion_colors[emotion]
            
            html_content += f"""
                <div class="emotion-bar">
                    <div class="emotion-fill" style="width: {percentage}%; background: {color};">
                        {emotion}: {count} ({percentage:.1f}%)
                    </div>
                </div>
            """
        
        # Add session table
        if self.session_data:
            html_content += """
                <div class="sessions">
                    <h2>Recorded Sessions</h2>
                    <table>
                        <tr>
                            <th>Timestamp</th>
                            <th>Duration (s)</th>
                            <th>Frames</th>
                            <th>Dominant Emotion</th>
                        </tr>
            """
            
            for session in self.session_data:
                html_content += f"""
                    <tr>
                        <td>{session['timestamp']}</td>
                        <td>{session['duration']}</td>
                        <td>{session['total_frames']}</td>
                        <td>{session['dominant_emotion']}</td>
                    </tr>
                """
            
            html_content += "</table></div>"
        
        html_content += """
            </div>
        </body>
        </html>
        """
        
        # Save file
        with open(filename, 'w') as f:
            f.write(html_content)
        
        messagebox.showinfo("Success", f"Report saved as {filename}")
        
        # Open in browser
        import webbrowser
        webbrowser.open(filename)
    
    def clear_analytics(self):
        """Clear all analytics data"""
        if messagebox.askyesno("Confirm", "Clear all recorded data?"):
            self.emotion_history.clear()
            self.emotion_timestamps.clear()
            self.emotion_counts = {emotion: 0 for emotion in self.emotions}
            self.session_data.clear()
            
            self.current_emotion_label.config(text="---", fg='#ecf0f1')
            self.confidence_label.config(text="Confidence: ---%")
            
            self.update_charts()
            messagebox.showinfo("Success", "Data cleared")
    
    def hex_to_bgr(self, hex_color):
        """Convert hex color to BGR tuple"""
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return (rgb[2], rgb[1], rgb[0])
    
    def on_closing(self):
        """Handle window closing"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()

# Main execution
if __name__ == "__main__":
    root = tk.Tk()
    
    # Ask for model path
    model_path = filedialog.askopenfilename(
        title="Select Emotion Detection Model",
        filetypes=[("H5 files", "*.h5"), ("All files", "*.*")],
        initialdir="models"
    )
    
    if not model_path:
        print("No model selected. Exiting...")
        exit()
    
    app = EmotionDetectionDashboard(root, model_path)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()