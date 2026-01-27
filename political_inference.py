"""Real-time inference for political content detection.

Provides Flask API for serving the political content classifier model
with child safety gating integrated.
"""

import os
import json
import base64
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
from io import BytesIO
from datetime import datetime

from flask import Flask, request, jsonify
from google.cloud import aiplatform
import numpy as np
from PIL import Image

from political_content_generator import ChildSafetyGate, PoliticalContentClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)


class PoliticalContentInferenceEngine:
    """Real-time inference engine for political content."""

    def __init__(self, project_id: str, endpoint_id: str):
        """Initialize inference engine.
        
        Args:
            project_id: Google Cloud project ID
            endpoint_id: Vertex AI endpoint resource ID
        """
        self.project_id = project_id
        self.endpoint_id = endpoint_id
        self.endpoint = aiplatform.Endpoint(endpoint_id)
        self.vision_classifier = PoliticalContentClassifier(project_id)
        self.safety_gate = ChildSafetyGate()
        self.inference_count = 0
        self.cached_results = {}  # Cache for repeated images

    def preprocess_image(self, image_data: bytes) -> Tuple[np.ndarray, str]:
        """Preprocess image for inference.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Tuple of (image_array, image_hash)
        """
        img = Image.open(BytesIO(image_data)).convert('RGB')
        img = img.resize((512, 512))
        img_array = np.array(img)
        
        # Create hash for caching
        img_hash = hash(img_data.hex())
        
        return img_array, str(img_hash)

    def predict_political_content(self, image_data: bytes) -> Dict:
        """Predict if image contains political content.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Dict with prediction results
        """
        img_array, img_hash = self.preprocess_image(image_data)
        
        # Check cache
        if img_hash in self.cached_results:
            return self.cached_results[img_hash]
        
        # Prepare for model inference
        instances = [
            {
                'imageData': base64.b64encode(image_data).decode('utf-8')
            }
        ]
        
        try:
            response = self.endpoint.predict(instances=instances)
            predictions = response.predictions[0]
            
            # Extract political content score
            political_score = 0.0
            if isinstance(predictions, dict):
                # Find the political content class
                if 'political_content' in predictions:
                    political_score = float(predictions['political_content'])
                else:
                    # Get highest score if it's a classification output
                    scores = [float(v) for v in predictions.values() if isinstance(v, (int, float))]
                    political_score = max(scores) if scores else 0.0
            else:
                political_score = float(predictions) if predictions else 0.0
            
            result = {
                'political_score': political_score,
                'is_political': political_score > 0.5,
                'timestamp': datetime.utcnow().isoformat(),
                'model': 'political-content-classifier-v1',
            }
            
            # Cache result
            self.cached_results[img_hash] = result
            self.inference_count += 1
            
            logger.info(f"Prediction: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Inference error: {str(e)}")
            return {
                'error': str(e),
                'political_score': 0.0,
                'is_political': False,
            }

    def gate_content_for_user(
        self,
        political_score: float,
        user_age: int,
        user_id: Optional[str] = None,
    ) -> Dict:
        """Gate content based on user age and content score.
        
        Args:
            political_score: Political content confidence
            user_age: User age in years
            user_id: Optional user ID for logging
            
        Returns:
            Dict with gating decision and reasoning
        """
        should_show, reason = self.safety_gate.should_show_content(user_age, political_score)
        
        gating_result = {
            'allow': should_show,
            'reason': reason,
            'user_age_group': self._get_age_group(user_age),
            'political_score': political_score,
            'timestamp': datetime.utcnow().isoformat(),
        }
        
        if user_id:
            gating_result['user_id'] = user_id
        
        logger.info(f"Gating result for user {user_id}: {gating_result}")
        return gating_result

    @staticmethod
    def _get_age_group(age: int) -> str:
        """Get age group name."""
        if age < 13:
            return 'under_13'
        elif age < 18:
            return 'teen_13_17'
        else:
            return 'adult_18_plus'

    def get_stats(self) -> Dict:
        """Get inference statistics."""
        return {
            'total_inferences': self.inference_count,
            'cached_results': len(self.cached_results),
            'endpoint_id': self.endpoint_id,
            'timestamp': datetime.utcnow().isoformat(),
        }


# Initialize inference engine
inference_engine = None


def init_inference_engine(project_id: str, endpoint_id: str):
    """Initialize the global inference engine."""
    global inference_engine
    inference_engine = PoliticalContentInferenceEngine(project_id, endpoint_id)
    logger.info(f"Initialized inference engine for endpoint {endpoint_id}")


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat()})


@app.route('/predict', methods=['POST'])
def predict():
    """Predict political content in image.
    
    Request:
        image: Base64-encoded image data
        
    Response:
        political_score: Confidence score [0, 1]
        is_political: Boolean flag
    """
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'Missing image file'}), 400
        
        file = request.files['image']
        image_data = file.read()
        
        # Run prediction
        result = inference_engine.predict_political_content(image_data)
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict_b64', methods=['POST'])
def predict_base64():
    """Predict political content from base64 image.
    
    Request JSON:
        image_base64: Base64-encoded image data
        
    Response:
        political_score, is_political, timestamp
    """
    try:
        data = request.get_json()
        if 'image_base64' not in data:
            return jsonify({'error': 'Missing image_base64'}), 400
        
        image_data = base64.b64decode(data['image_base64'])
        result = inference_engine.predict_political_content(image_data)
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/gate', methods=['POST'])
def gate_content():
    """Gate political content for user by age.
    
    Request JSON:
        political_score: Confidence score [0, 1]
        user_age: Age of user in years
        user_id: (Optional) User identifier
        
    Response:
        allow: Boolean (show content or not)
        reason: Explanation
        user_age_group: Age category
    """
    try:
        data = request.get_json()
        
        if 'political_score' not in data or 'user_age' not in data:
            return jsonify({'error': 'Missing political_score or user_age'}), 400
        
        result = inference_engine.gate_content_for_user(
            political_score=float(data['political_score']),
            user_age=int(data['user_age']),
            user_id=data.get('user_id'),
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Gating error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict-and-gate', methods=['POST'])
def predict_and_gate():
    """End-to-end: Predict AND gate content for user.
    
    Request:
        image: Image file OR image_base64: Base64 image
        user_age: Age of user
        user_id: (Optional) User ID
        
    Response:
        prediction: Political content prediction
        gating: Content gating decision
    """
    try:
        # Get image
        image_data = None
        if 'image' in request.files:
            image_data = request.files['image'].read()
        elif 'image_base64' in request.form:
            image_data = base64.b64decode(request.form['image_base64'])
        else:
            return jsonify({'error': 'Missing image or image_base64'}), 400
        
        # Get user age
        if 'user_age' not in request.form:
            return jsonify({'error': 'Missing user_age'}), 400
        user_age = int(request.form['user_age'])
        user_id = request.form.get('user_id')
        
        # Predict
        prediction = inference_engine.predict_political_content(image_data)
        
        # Gate
        gating = inference_engine.gate_content_for_user(
            political_score=prediction['political_score'],
            user_age=user_age,
            user_id=user_id,
        )
        
        return jsonify({
            'prediction': prediction,
            'gating': gating,
        }), 200
        
    except Exception as e:
        logger.error(f"Predict-and-gate error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get inference engine statistics."""
    return jsonify(inference_engine.get_stats())


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-id', required=True, help='Google Cloud project ID')
    parser.add_argument('--endpoint-id', required=True, help='Vertex AI endpoint ID')
    parser.add_argument('--port', type=int, default=5000, help='Flask port')
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    
    args = parser.parse_args()
    
    # Initialize
    init_inference_engine(args.project_id, args.endpoint_id)
    
    # Run
    app.run(host='0.0.0.0', port=args.port, debug=args.debug)
