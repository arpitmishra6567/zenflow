import numpy as np
import tensorflow as tf
import cv2
import os
from utils.helpers import load_config

class ZenFlowPredictor:
    def __init__(self):
        self.config = load_config()
        self.img_size = self.config['data']['img_size']
        self.class_names = self.config['data']['class_names']
        self.model_path = self.config['training']['model_save_path']
        
        if os.path.exists(self.model_path):
            self.model = tf.keras.models.load_model(self.model_path)
        else:
            raise FileNotFoundError(f"Model not found at {self.model_path}. Please train the model first.")

    def preprocess_image(self, image_path):
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(self.img_size, self.img_size))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) / 255.0
        return img_array

    def predict_image(self, image_path):
        img_array = self.preprocess_image(image_path)
        predictions = self.model.predict(img_array)[0]
        max_idx = np.argmax(predictions)
        confidence = predictions[max_idx]
        
        predicted_class = self.class_names[max_idx] if confidence >= self.config['inference']['confidence_threshold'] else "Uncertain/Low Confidence"
        return predicted_class, confidence

    def predict_video(self, video_path, frame_skip=10):
        cap = cv2.VideoCapture(video_path)
        predictions_list = []
        count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if count % frame_skip == 0:
                frame_resized = cv2.resize(frame, (self.img_size, self.img_size))
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                img_array = np.expand_dims(frame_rgb, axis=0) / 255.0
                pred = self.model.predict(img_array, verbose=0)[0]
                predictions_list.append(pred)
            count += 1
            
        cap.release()
        
        if not predictions_list:
            return "No frames processed", 0.0
            
        avg_predictions = np.mean(predictions_list, axis=0)
        max_idx = np.argmax(avg_predictions)
        confidence = avg_predictions[max_idx]
        predicted_class = self.class_names[max_idx] if confidence >= self.config['inference']['confidence_threshold'] else "Uncertain/Low Confidence"
        
        return predicted_class, float(confidence)