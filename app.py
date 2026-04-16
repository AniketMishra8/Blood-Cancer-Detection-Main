"""
============================================================================
 Blood Cancer (Leukemia) Early Detection — Flask Web Application
============================================================================
 A web application for blood cancer detection using deep learning.
 Features:
   - Image upload and AI prediction
   - Patient profile management
   - Analysis history tracking
   - Model transparency & insights
============================================================================
"""

import os
import json
import uuid
import sqlite3
from datetime import datetime
from functools import wraps

import numpy as np
import cv2
from PIL import Image
from flask import (
    Flask, render_template, request, jsonify, redirect,
    url_for, flash, send_from_directory
)
from flask_cors import CORS

# TensorFlow import (lazy-loaded for faster startup)
tf = None
model = None

# ============================================================================
# CONFIGURATION
# ============================================================================

app = Flask(__name__)
app.secret_key = 'blood-cancer-detection-secret-key-2025'
CORS(app)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(SCRIPT_DIR, 'uploads')
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
DB_DIR = os.path.join(SCRIPT_DIR, 'database')
MODEL_PATH = os.path.join(MODEL_DIR, 'leukemia_vgg19_best_model.keras')
METRICS_PATH = os.path.join(MODEL_DIR, 'model_metrics.json')
DB_PATH = os.path.join(DB_DIR, 'app.db')

IMG_SIZE = 128
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)


# ============================================================================
# DATABASE
# ============================================================================

def get_db():
    """Get SQLite database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            blood_group TEXT,
            contact TEXT,
            medical_history TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            patient_id TEXT,
            image_filename TEXT,
            prediction TEXT,
            confidence REAL,
            risk_level TEXT,
            details TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients (id)
        )
    ''')

    conn.commit()
    conn.close()


# ============================================================================
# MODEL LOADING
# ============================================================================

def _build_model_architecture():
    """Rebuild the exact same model architecture used during training."""
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
    )
    from tensorflow.keras.applications import VGG19

    base_model = VGG19(
        weights=None,
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    for layer in base_model.layers[:-8]:
        layer.trainable = False
    for layer in base_model.layers[-8:]:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(1, activation='sigmoid')(x)

    mdl = Model(inputs=base_model.input, outputs=x)
    mdl.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return mdl


def load_model():
    """Load the trained TensorFlow model."""
    global tf, model

    if model is not None:
        return model

    try:
        import tensorflow as _tf
        tf = _tf

        if not os.path.exists(MODEL_PATH):
            print(f"  [WARNING] Model not found at {MODEL_PATH}")
            print(f"    Run 'python train_model.py' first to train the model.")
            model = None
            return model

        # Try direct loading first
        try:
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            print(f"  [OK] Model loaded directly from {MODEL_PATH}")
        except Exception as direct_err:
            print(f"  [WARNING] Direct load failed ({direct_err}), rebuilding architecture...")
            model = _build_model_architecture()
            model.load_weights(MODEL_PATH)
            print(f"  [OK] Model loaded via weight transfer from {MODEL_PATH}")

    except Exception as e:
        print(f"  [ERROR] Error loading model: {e}")
        model = None

    return model


def preprocess_image(image_path):
    """Preprocess an image for model prediction (VGG19 preprocessing)."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)
    # VGG19 expects BGR mean subtraction, NOT /255.0 normalization
    img = tf.keras.applications.vgg19.preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


def validate_blood_cell_image(image_path):
    """
    Validate if the uploaded image is likely a blood cell microscopy image.
    The C-NMC_Leukemia dataset images have a predominantly black background.
    """
    import cv2
    import numpy as np
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False, "Unable to read the image file."
        
    # Calculate ratio of very dark pixels (background)
    total_pixels = img.shape[0] * img.shape[1]
    dark_ratio = np.sum(img < 20) / total_pixels
    
    # Calculate ratio of bright pixels (the cell itself)
    bright_ratio = np.sum(img > 50) / total_pixels
    
    # Check heuristic (typical C-NMC images have > 40% dark background)
    if dark_ratio < 0.30: # Lenient threshold, dataset is usually > 70%
        return False, "Image rejected: Does not appear to be a standard blood cell microscopy scan (missing characteristic dark background). Please only upload cell scans."
        
    if bright_ratio < 0.005:
        return False, "Image rejected: Too dark or empty (no clear cell structural contrast detected)."
        
    return True, "Valid"


def predict_image(image_path):
    """Run prediction on an image."""
    # First validate if the image is actually a blood scan
    is_valid, validation_msg = validate_blood_cell_image(image_path)
    if not is_valid:
        return {
            'prediction': 'Invalid Image',
            'confidence': 0.0,
            'risk_level': 'invalid',
            'class_label': 'N/A',
            'probabilities': {
                'ALL (Cancer)': 0.0,
                'HEM (Normal)': 0.0
            },
            'demo_mode': False,
            'message': validation_msg
        }

    mdl = load_model()

    if mdl is None:
        # Return demo prediction if model not available
        return {
            'prediction': 'Model Not Trained',
            'confidence': 0.0,
            'risk_level': 'unknown',
            'class_label': 'N/A',
            'probabilities': {
                'ALL (Cancer)': 0.0,
                'HEM (Normal)': 0.0
            },
            'demo_mode': True,
            'message': 'Model not found. Please train the model first using train_model.py'
        }

    img = preprocess_image(image_path)
    prediction = mdl.predict(img, verbose=0)
    prob = float(prediction[0][0])

    if prob > 0.5:
        class_label = 'ALL (Acute Lymphoblastic Leukemia)'
        risk_level = 'high' if prob > 0.8 else 'moderate'
        confidence = prob
    else:
        class_label = 'HEM (Normal/Healthy)'
        risk_level = 'low'
        confidence = 1 - prob

    return {
        'prediction': class_label,
        'confidence': round(float(confidence) * 100, 2),
        'risk_level': risk_level,
        'class_label': 'ALL' if prob > 0.5 else 'HEM',
        'probabilities': {
            'ALL (Cancer)': round(float(prob) * 100, 2),
            'HEM (Normal)': round(float(1 - prob) * 100, 2)
        },
        'demo_mode': False
    }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model_metrics():
    """Load model metrics from JSON file."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return None


# ============================================================================
# WEB ROUTES
# ============================================================================

@app.route('/')
@app.route('/<path:path>')
def serve_react(path=''):
    """Serve React build in production, or redirect to dev server info."""
    build_dir = os.path.join(SCRIPT_DIR, 'frontend', 'dist')
    if os.path.exists(build_dir):
        # Production: serve React build
        file_path = os.path.join(build_dir, path)
        if path and os.path.exists(file_path):
            return send_from_directory(build_dir, path)
        return send_from_directory(build_dir, 'index.html')
    # Dev mode: return helpful message
    return jsonify({
        'message': 'React dev server is running on http://localhost:5173',
        'api': 'Flask API is running here on port 5000'
    })


@app.route('/api/metrics')
def api_metrics():
    """Return model metrics JSON."""
    metrics = get_model_metrics()
    if metrics:
        return jsonify(metrics)
    return jsonify({})


# ============================================================================
# API: PREDICTION
# ============================================================================

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Upload image and get prediction."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400

    # Save uploaded file
    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # Run prediction
        result = predict_image(filepath)
        result['image_filename'] = filename

        # Always save analysis to database
        patient_id = request.form.get('patient_id') or None
        analysis_id = uuid.uuid4().hex
        conn = get_db()
        conn.execute('''
            INSERT INTO analyses (id, patient_id, image_filename, prediction, confidence, risk_level, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            analysis_id,
            patient_id,
            filename,
            result['prediction'],
            result['confidence'],
            result['risk_level'],
            json.dumps(result)
        ))
        conn.commit()
        conn.close()
        result['analysis_id'] = analysis_id

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================================
# API: PATIENTS
# ============================================================================

@app.route('/api/patients', methods=['GET'])
def get_patients():
    """List all patients."""
    conn = get_db()
    patients = conn.execute('''
        SELECT p.*, COUNT(a.id) as analysis_count
        FROM patients p
        LEFT JOIN analyses a ON p.id = a.patient_id
        GROUP BY p.id
        ORDER BY p.created_at DESC
    ''').fetchall()
    conn.close()

    return jsonify([dict(p) for p in patients])


@app.route('/api/patients', methods=['POST'])
def create_patient():
    """Create a new patient profile."""
    data = request.get_json()

    if not data or 'name' not in data:
        return jsonify({'error': 'Patient name is required'}), 400

    patient_id = uuid.uuid4().hex
    conn = get_db()
    conn.execute('''
        INSERT INTO patients (id, name, age, gender, blood_group, contact, medical_history)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        patient_id,
        data['name'],
        data.get('age'),
        data.get('gender'),
        data.get('blood_group'),
        data.get('contact'),
        data.get('medical_history', '')
    ))
    conn.commit()
    conn.close()

    return jsonify({'id': patient_id, 'message': 'Patient created successfully'}), 201


@app.route('/api/patients/<patient_id>', methods=['GET'])
def get_patient(patient_id):
    """Get a specific patient with their analyses."""
    conn = get_db()
    patient = conn.execute('SELECT * FROM patients WHERE id = ?', (patient_id,)).fetchone()

    if not patient:
        conn.close()
        return jsonify({'error': 'Patient not found'}), 404

    analyses = conn.execute('''
        SELECT * FROM analyses WHERE patient_id = ? ORDER BY created_at DESC
    ''', (patient_id,)).fetchall()
    conn.close()

    result = dict(patient)
    result['analyses'] = [dict(a) for a in analyses]
    return jsonify(result)


@app.route('/api/patients/<patient_id>', methods=['PUT'])
def update_patient(patient_id):
    """Update a patient profile."""
    data = request.get_json()
    conn = get_db()

    patient = conn.execute('SELECT * FROM patients WHERE id = ?', (patient_id,)).fetchone()
    if not patient:
        conn.close()
        return jsonify({'error': 'Patient not found'}), 404

    conn.execute('''
        UPDATE patients SET name=?, age=?, gender=?, blood_group=?, contact=?, medical_history=?, updated_at=?
        WHERE id=?
    ''', (
        data.get('name', patient['name']),
        data.get('age', patient['age']),
        data.get('gender', patient['gender']),
        data.get('blood_group', patient['blood_group']),
        data.get('contact', patient['contact']),
        data.get('medical_history', patient['medical_history']),
        datetime.now().isoformat(),
        patient_id
    ))
    conn.commit()
    conn.close()

    return jsonify({'message': 'Patient updated successfully'})


@app.route('/api/patients/<patient_id>', methods=['DELETE'])
def delete_patient(patient_id):
    """Delete a patient and their analyses."""
    conn = get_db()
    conn.execute('DELETE FROM analyses WHERE patient_id = ?', (patient_id,))
    conn.execute('DELETE FROM patients WHERE id = ?', (patient_id,))
    conn.commit()
    conn.close()

    return jsonify({'message': 'Patient deleted successfully'})


# ============================================================================
# API: ANALYSIS HISTORY
# ============================================================================

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get all analysis history."""
    conn = get_db()
    history = conn.execute('''
        SELECT a.*, p.name as patient_name
        FROM analyses a
        LEFT JOIN patients p ON a.patient_id = p.id
        ORDER BY a.created_at DESC
        LIMIT 50
    ''').fetchall()
    conn.close()

    return jsonify([dict(h) for h in history])


# ============================================================================
# API: MODEL TRANSPARENCY
# ============================================================================

@app.route('/api/model-info', methods=['GET'])
def get_model_info():
    """Get model information for transparency page."""
    metrics = get_model_metrics()

    info = {
        'model_name': 'VGG19 + Transfer Learning',
        'description': 'A deep learning model based on VGG19 architecture with two-phase transfer learning, '
                       'fine-tuned for binary classification of blood cell microscopy images.',
        'input_size': f'{IMG_SIZE}x{IMG_SIZE}x3',
        'classes': {
            'HEM': 'Normal/Healthy hematogones (blood cells)',
            'ALL': 'Acute Lymphoblastic Leukemia (cancerous cells)'
        },
        'dataset': {
            'name': 'C-NMC Leukemia Classification Dataset',
            'source': 'SBILab, IIIT Delhi / AIIMS New Delhi',
            'training_samples': '~10,661 images',
            'image_format': 'BMP microscopy images'
        },
        'architecture': {
            'base_model': 'VGG19 (pre-trained on ImageNet)',
            'technique': 'Two-Phase Transfer Learning with fine-tuning',
            'classifier': 'GlobalAveragePooling -> Dense(256) + BatchNorm + Dropout -> Dense(128) + Dropout -> Dense(1, sigmoid)',
            'optimizer': 'Adam (Phase 1: lr=0.001, Phase 2: lr=0.00001)',
            'loss_function': 'Binary Crossentropy',
            'data_augmentation': 'Rotation, shifts, flips, zoom, class weights'
        },
        'training_metrics': metrics,
        'model_available': os.path.exists(MODEL_PATH),
        'limitations': [
            'This model is for screening purposes only and should NOT replace professional medical diagnosis.',
            'The model was trained on a specific dataset and may not generalize to all types of blood cell images.',
            'Image quality and preparation method can significantly affect prediction accuracy.',
            'Always consult a qualified hematologist for proper diagnosis.'
        ],
        'transparency_notes': [
            'The model uses VGG19 as a feature extractor, pre-trained on ImageNet.',
            'Two-phase training: head first (frozen base), then fine-tuning deeper layers.',
            'Confidence scores represent the model\'s certainty, not medical probability.',
            'False positives and false negatives are possible — clinical validation is essential.'
        ]
    }

    return jsonify(info)


# ============================================================================
# STATIC FILES
# ============================================================================

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(UPLOAD_FOLDER, filename)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    init_db()
    print("\n" + "="*60)
    print("  Blood Cancer Detection - Web Application")
    print("="*60)

    if os.path.exists(MODEL_PATH):
        print("  [OK] Trained model found. Loading...")
        load_model()
    else:
        print("  [WARNING] No trained model found.")
        print("    Run 'python train_model.py' first to train the model.")
        print("    The app will run in DEMO MODE with simulated predictions.")

    print("\n  Starting server at http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
