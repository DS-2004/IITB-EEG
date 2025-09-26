# backend/app.py
import sys
import os
import numpy as np
import pandas as pd
import pickle
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
from flask import send_from_directory

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
CORS(app)

# Global variables to store models and data
models = {}
scalers = {}
feature_dimensions = {}

# @app.route('/api/health', methods=['GET'])
# def health_check():
#     return jsonify({"status": "healthy", "message": "EEG Emotion Recognition API is running"})

@app.route('/api/load-models', methods=['POST'])
def load_models():
    """Load all trained models into memory"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))  # backend/
        models_dir = os.path.join(base_dir, 'models')
        processed_dir = os.path.join(base_dir, 'processed')

        
        # Load HMM model
        with open(os.path.join(models_dir, 'hmm_model.pkl'), 'rb') as f:
            models['hmm'] = pickle.load(f)
        
        # Load RNN-HMM model
        from notebooks.rnn_hmm_hybrid import RNNHMM
        from config import HMM_PARAMS, RNN_HMM_PARAMS
        
        rnn_hmm_model = RNNHMM(
            input_dim=feature_dimensions.get('input_dim', 101),  # Will be updated
            hidden_dim=RNN_HMM_PARAMS['hidden_dim'],
            num_layers=RNN_HMM_PARAMS['num_layers'],
            output_dim=HMM_PARAMS['n_components'],
            dropout=RNN_HMM_PARAMS['dropout']
        )
        rnn_hmm_model.load_state_dict(torch.load(os.path.join(models_dir, 'rnn_hmm_model.pt')))
        rnn_hmm_model.eval()
        models['rnn_hmm'] = rnn_hmm_model
        
        # Load feature scalers
        with open(os.path.join(processed_dir, 'preprocessed_data.pkl'), 'rb') as f:
            preprocessed_data = pickle.load(f)
            scalers.update(preprocessed_data['scalers'])
        
        # Load engineered features to get dimensions
        with open(os.path.join(processed_dir, 'engineered_features.pkl'), 'rb') as f:
            engineered_data = pickle.load(f)
            feature_dimensions['input_dim'] = engineered_data['features'].shape[1]
            feature_dimensions['sequence_length'] = 50  # Default sequence length
        
        return jsonify({
            "status": "success",
            "message": "All models loaded successfully",
            "models_loaded": list(models.keys()),
            "feature_dimension": feature_dimensions['input_dim']
        })
    
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/predict/hmm', methods=['POST'])
def predict_hmm():
    """Predict using HMM model"""
    try:
        data = request.json
        features = np.array(data.get('features', []))
        
        if len(features) == 0:
            return jsonify({"error": "No features provided"}), 400
        
        # Ensure correct feature dimensions
        if features.shape[0] != feature_dimensions['input_dim']:
            return jsonify({
                "error": f"Expected {feature_dimensions['input_dim']} features, got {features.shape[0]}"
            }), 400
        
        # Reshape for HMM (single sample)
        features_reshaped = features.reshape(1, -1)
        
        # Predict using HMM
        hidden_state = models['hmm'].predict(features_reshaped)[0]
        probabilities = models['hmm'].predict_proba(features_reshaped)[0]
        
        # Map states to emotions (you can customize this mapping)
        emotion_mapping = {
            0: "Neutral", 1: "Focused", 2: "Confused", 
            3: "Engaged", 4: "Distracted"
        }
        
        predicted_emotion = emotion_mapping.get(hidden_state, "Unknown")
        confidence = probabilities[hidden_state]
        
        return jsonify({
            "model": "HMM",
            "predicted_emotion": predicted_emotion,
            "hidden_state": int(hidden_state),
            "confidence": float(confidence),
            "all_probabilities": {
                emotion_mapping.get(i, f"State_{i}"): float(prob) 
                for i, prob in enumerate(probabilities)
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/predict/rnn-hmm', methods=['POST'])
def predict_rnn_hmm():
    """Predict using RNN-HMM hybrid model"""
    try:
        data = request.json
        features = np.array(data.get('features', []))
        
        if len(features) == 0:
            return jsonify({"error": "No features provided"}), 400
        
        # Convert to tensor and add batch dimension
        features_tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)  # [1, 1, features]
        
        # Predict
        with torch.no_grad():
            outputs = models['rnn_hmm'](features_tensor)
            probabilities = outputs.squeeze().numpy()
        
        predicted_state = np.argmax(probabilities)
        confidence = probabilities[predicted_state]
        
        emotion_mapping = {
            0: "Neutral", 1: "Focused", 2: "Confused", 
            3: "Engaged", 4: "Distracted"
        }
        
        return jsonify({
            "model": "RNN-HMM",
            "predicted_emotion": emotion_mapping.get(predicted_state, "Unknown"),
            "hidden_state": int(predicted_state),
            "confidence": float(confidence),
            "all_probabilities": {
                emotion_mapping.get(i, f"State_{i}"): float(prob) 
                for i, prob in enumerate(probabilities)
            }
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/predict/seq2seq', methods=['POST'])
def predict_seq2seq():
    """Predict using Seq2Seq with Attention model (sequence prediction)"""
    try:
        data = request.json
        sequence = np.array(data.get('sequence', []))
        
        if len(sequence) == 0:
            return jsonify({"error": "No sequence provided"}), 400
        
        # This would require loading your seq2seq model
        # For now, return a placeholder response
        return jsonify({
            "model": "Seq2Seq-Attention",
            "message": "Sequence prediction endpoint - model loading to be implemented",
            "input_sequence_length": len(sequence)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/models/available', methods=['GET'])
def get_available_models():
    """Get list of available models"""
    return jsonify({
        "available_models": list(models.keys()),
        "feature_dimension": feature_dimensions.get('input_dim', 'Not loaded'),
        "models_loaded": len(models) > 0
    })

@app.route('/api/data/features', methods=['GET'])
def get_feature_info():
    """Get information about feature dimensions and requirements"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        processed_dir = os.path.join(base_dir, 'processed')  # ✅ inside backend

        with open(os.path.join(processed_dir, 'engineered_features.pkl'), 'rb') as f:
            data = pickle.load(f)
            feature_shape = data['features'].shape

        return jsonify({
            "feature_dimensions": feature_shape[1],
            "total_samples": feature_shape[0],
            "required_input_length": feature_shape[1]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
@app.route('/api/trajectories', methods=['GET'])
def get_trajectories():
    """Return trajectory data as JSON"""
    try:
        # Example dummy data (replace with your real trajectories later)
        data = {
            "trajectories": [[1.2, 2.3], [2.1, 3.5], [3.0, 4.2]],
            "states": [0, 1, 2]
        }
        return jsonify({"data": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/trajectories/image', methods=['GET'])
def get_trajectories_image():
    """Serve trajectory image for visualization"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(base_dir, 'results')
        return send_from_directory(results_dir, 'trajectories_hmm.png', mimetype='image/png')
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("Starting EEG Emotion Recognition API...")
    print("Make sure to call /api/load-models first to load the trained models")
    app.run(debug=True, host='0.0.0.0', port=5000)