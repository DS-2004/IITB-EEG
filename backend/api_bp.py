from flask import Blueprint, jsonify, request

api_bp = Blueprint('api', __name__, url_prefix='/api')

@api_bp.route('/predict/hmm', methods=['POST'])
def predict_hmm():
    # prediction logic here
    return jsonify({"emotion": "Focused"})
