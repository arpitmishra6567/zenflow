import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from inference.predict import ZenFlowPredictor
from research.logger import log_prediction, get_analytics

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'outputs/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize predictor globally
try:
    predictor = ZenFlowPredictor()
except Exception as e:
    print(f"Warning: {e}")
    predictor = None

def get_feedback(pose_name):
    feedback_dict = {
        "Downdog": "Ensure your spine is straight and heels are reaching for the floor.",
        "Goddess": "Keep your knees tracking over your toes and sink your hips low.",
        "Plank": "Engage your core. Your body should form a straight line.",
        "Tree": "Find a focal point to balance. Press your foot into your inner thigh.",
        "Warrior2": "Keep your front knee at 90 degrees and extend arms powerfully."
    }
    return feedback_dict.get(pose_name, "Keep practicing and maintaining steady breath!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/image', methods=['GET', 'POST'])
def image_prediction():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if predictor is None:
            return "Error: Model not loaded. Please train the model first."
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        pose, conf = predictor.predict_image(filepath)
        log_prediction(filename, pose, conf, mode="Image")
        
        return render_template('image.html', pose=pose, confidence=f"{conf*100:.2f}%", feedback=get_feedback(pose))
        
    return render_template('image.html')

@app.route('/video', methods=['GET', 'POST'])
def video_prediction():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if predictor is None:
            return "Error: Model not loaded. Please train the model first."
            
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        pose, conf = predictor.predict_video(filepath)
        log_prediction(filename, pose, conf, mode="Video")
        
        return render_template('video.html', pose=pose, confidence=f"{conf*100:.2f}%", feedback=get_feedback(pose))
        
    return render_template('video.html')

@app.route('/analytics')
def analytics():
    stats = get_analytics()
    return render_template('analytics.html', stats=stats)

if __name__ == '__main__':
    app.run(debug=True, port=5000)