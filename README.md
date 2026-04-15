# ZenFlow - Enlightened Yoga Pose Classification Via Transfer Learning Mastery

ZenFlow is an end-to-end Deep Learning web application utilizing Transfer Learning (MobileNetV2) to accurately classify yoga poses from images and video frames.

## Features
* **Image Prediction:** Instantly classify an uploaded yoga image.
* **Video Prediction:** Upload a video clip to get aggregated and smoothed classification.
* **Confidence & Feedback:** Provides custom tips and alignments based on predicted poses.
* **Analytics Logging:** Keeps track of all processed requests in a CSV log for research.

## Setup Instructions

1. **Install Virtual Environment (Optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\\Scripts\\activate
   ```

2. **Install Requirements:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Preparation:**
   Place your training data in `data/train` and validation data in `data/val`, ensuring subfolders correspond to your classes.

4. **Training the Model:**
   ```bash
   python -m training.train
   ```

5. **Running the Web App:**
   ```bash
   python app.py
   ```
   Navigate to `http://localhost:5000` in your web browser.

## Future Enhancements
* Incorporate MediaPipe skeletal detection.
* Implement Grad-CAM based heatmaps to show active body areas.
* Allow real-time webcam inference on the browser.