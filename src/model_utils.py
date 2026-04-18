# src/model_utils.py

import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

def load_pipeline():
    model = joblib.load(os.path.join(BASE_DIR, "models/svm_model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models/scaler.pkl"))
    pca = joblib.load(os.path.join(BASE_DIR, "models/pca.pkl"))
    
    return model, scaler, pca