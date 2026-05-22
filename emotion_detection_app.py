# =========================================================
# REAL-TIME FACIAL EMOTION DETECTION APP
# =========================================================

import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import pickle
import os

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

# Main application
def main():
    print("🎭 Real-Time Emotion Detection")
    print("================================")
    
    # Load model
    model, label_encoder = load_model()
    if model is None:
        return
    
    # Transform for preprocessing
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
    ])
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Start camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("✅ Camera started. Press 'q' to quit.")
    print("📊 Detecting emotions...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Process each face
        for (x, y, w, h) in faces:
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
        
        # Add instructions
        cv2.putText(frame, "Press 'q' to quit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Emotion Detection', frame)
        
        # Break loop on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Application closed.")

if __name__ == "__main__":
    main()
