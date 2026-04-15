import pandas as pd
import os
from datetime import datetime
from utils.helpers import load_config

config = load_config()
log_path = config['inference']['log_path']

def log_prediction(filename, predicted_class, confidence, mode="Image"):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "mode": mode,
        "predicted_class": predicted_class,
        "confidence": round(float(confidence), 4)
    }
    
    df = pd.DataFrame([data])
    if not os.path.exists(log_path):
        df.to_csv(log_path, index=False)
    else:
        df.to_csv(log_path, mode='a', header=False, index=False)

def get_analytics():
    if not os.path.exists(log_path):
        return None
    df = pd.read_csv(log_path)
    stats = {
        "total_predictions": len(df),
        "most_frequent_pose": df['predicted_class'].mode()[0] if not df.empty else "N/A",
        "average_confidence": f"{df['confidence'].mean():.2f}" if not df.empty else "0.0"
    }
    return stats