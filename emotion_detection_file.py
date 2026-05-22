# =========================================================
# FILE-BASED FACIAL EMOTION DETECTION
# =========================================================

import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import pickle
import os
import time
from datetime import datetime

# Load the trained model
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 6 * 6)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# Load model and label encoder
def load_model():
    model = EmotionCNN()
    model_path = "models/emotion_model.pth"
    encoder_path = "models/label_encoder.pkl"
    
    if not os.path.exists(model_path):
        print("❌ Model not found. Please train the model first using pytorch_emotion_train.py")
        return None, None
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    return model, label_encoder

# Emotion detection function
def detect_emotion(face, model, label_encoder, transform):
    # Preprocess face
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face_resized = cv2.resize(face_gray, (48, 48))
    face_tensor = transform(face_resized).unsqueeze(0)
    
    # Predict emotion
    with torch.no_grad():
        outputs = model(face_tensor)
        _, predicted = torch.max(outputs, 1)
        emotion = label_encoder.inverse_transform([predicted.item()])[0]
        
        # Get confidence scores
        probabilities = torch.softmax(outputs, dim=1)
        confidence = probabilities[0][predicted.item()].item()
    
    return emotion, confidence

# Process single image file
def process_image_file(image_path, model, label_encoder, transform):
    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Could not load image: {image_path}")
        return None
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    results = []
    
    # Process each face
    for i, (x, y, w, h) in enumerate(faces):
        # Extract face ROI
        face_roi = frame[y:y+h, x:x+w]
        
        # Detect emotion
        emotion, confidence = detect_emotion(face_roi, model, label_encoder, transform)
        
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Prepare emotion text
        emotion_text = f"{emotion} ({confidence:.2f})"
        
        # Determine color based on emotion
        emotion_colors = {
            'happy': (0, 255, 0),      # Green
            'sad': (255, 0, 0),        # Red
            'angry': (0, 0, 255),      # Blue
            'fear': (0, 255, 255),     # Yellow
            'surprise': (255, 0, 255), # Magenta
            'disgust': (128, 0, 128),   # Purple
            'neutral': (200, 200, 200) # Gray
        }
        color = emotion_colors.get(emotion, (255, 255, 255))
        
        # Draw emotion text
        cv2.putText(frame, emotion_text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        results.append({
            'face_id': i+1,
            'emotion': emotion,
            'confidence': confidence,
            'position': (x, y, w, h)
        })
    
    # Save result image
    output_path = f"output_{os.path.basename(image_path)}"
    cv2.imwrite(output_path, frame)
    
    return results, output_path

# Camera capture mode (saves snapshots)
def camera_mode(model, label_encoder, transform, num_snapshots=5):
    print("📸 Camera Mode - Taking snapshots...")
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Start camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    snapshot_count = 0
    results_log = []
    
    print("✅ Camera ready. Taking snapshots...")
    
    while snapshot_count < num_snapshots:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        snapshot_results = []
        
        # Process each face
        for i, (x, y, w, h) in enumerate(faces):
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Detect emotion
            emotion, confidence = detect_emotion(face_roi, model, label_encoder, transform)
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Prepare emotion text
            emotion_text = f"{emotion} ({confidence:.2f})"
            
            # Determine color based on emotion
            emotion_colors = {
                'happy': (0, 255, 0),      # Green
                'sad': (255, 0, 0),        # Red
                'angry': (0, 0, 255),      # Blue
                'fear': (0, 255, 255),     # Yellow
                'surprise': (255, 0, 255), # Magenta
                'disgust': (128, 0, 128),   # Purple
                'neutral': (200, 200, 200) # Gray
            }
            color = emotion_colors.get(emotion, (255, 255, 255))
            
            # Draw emotion text
            cv2.putText(frame, emotion_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            snapshot_results.append({
                'face_id': i+1,
                'emotion': emotion,
                'confidence': confidence
            })
        
        # Save snapshot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshot_{timestamp}_{snapshot_count+1}.jpg"
        cv2.imwrite(filename, frame)
        
        # Log results
        log_entry = {
            'timestamp': timestamp,
            'filename': filename,
            'faces_detected': len(faces),
            'results': snapshot_results
        }
        results_log.append(log_entry)
        
        print(f"📸 Snapshot {snapshot_count+1}/{num_snapshots} saved: {filename}")
        print(f"   Faces detected: {len(faces)}")
        for result in snapshot_results:
            print(f"   Face {result['face_id']}: {result['emotion']} ({result['confidence']:.2f})")
        
        snapshot_count += 1
        time.sleep(2)  # Wait 2 seconds between snapshots
    
    # Cleanup
    cap.release()
    
    # Save results log
    with open('emotion_detection_log.txt', 'w') as f:
        f.write("Emotion Detection Results Log\n")
        f.write("=" * 40 + "\n\n")
        for entry in results_log:
            f.write(f"Timestamp: {entry['timestamp']}\n")
            f.write(f"File: {entry['filename']}\n")
            f.write(f"Faces Detected: {entry['faces_detected']}\n")
            for result in entry['results']:
                f.write(f"  Face {result['face_id']}: {result['emotion']} ({result['confidence']:.2f})\n")
            f.write("\n")
    
    print(f"✅ Completed {num_snapshots} snapshots. Results saved to emotion_detection_log.txt")

# Main application
def main():
    print("🎭 Emotion Detection System")
    print("============================")
    
    # Load model
    model, label_encoder = load_model()
    if model is None:
        return
    
    # Transform for preprocessing
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
    ])
    
    print("✅ Model loaded successfully!")
    print("\nChoose mode:")
    print("1. Process image file")
    print("2. Camera snapshot mode")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        image_path = input("Enter image file path: ").strip()
        if os.path.exists(image_path):
            results, output_path = process_image_file(image_path, model, label_encoder, transform)
            if results:
                print(f"\n✅ Processing complete! Output saved to: {output_path}")
                print("Results:")
                for result in results:
                    print(f"  Face {result['face_id']}: {result['emotion']} ({result['confidence']:.2f})")
            else:
                print("❌ No faces detected in the image.")
        else:
            print("❌ File not found.")
    
    elif choice == '2':
        num_snapshots = input("Enter number of snapshots (default 5): ").strip()
        try:
            num_snapshots = int(num_snapshots) if num_snapshots else 5
        except:
            num_snapshots = 5
        
        camera_mode(model, label_encoder, transform, num_snapshots)
    
    else:
        print("❌ Invalid choice.")

if __name__ == "__main__":
    main()
