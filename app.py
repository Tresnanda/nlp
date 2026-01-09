from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import torch
import os
from model_loader import ModelLoader

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# Initialize model loader
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

loader = ModelLoader(device=device)

# Model paths
POS_MODEL_PATH = 'bilstm_crf_fasttext_char.pt'
NER_MODEL_PATH = 'ner_model_best.pt'
NER_POS_MODEL_PATH = 'ner_pos_model_best.pt'

# Load models at startup
models_loaded = {
    'pos': False,
    'ner': False,
    'ner_pos': False
}

try:
    if os.path.exists(POS_MODEL_PATH):
        loader.load_pos_model(POS_MODEL_PATH)
        models_loaded['pos'] = True
        print("✓ POS model loaded")
    else:
        print(f"⚠ POS model not found at {POS_MODEL_PATH}")
except Exception as e:
    print(f"✗ Error loading POS model: {e}")

try:
    if os.path.exists(NER_MODEL_PATH):
        loader.load_ner_model(NER_MODEL_PATH)
        models_loaded['ner'] = True
        print("✓ NER model loaded")
    else:
        print(f"⚠ NER model not found at {NER_MODEL_PATH}")
except Exception as e:
    print(f"✗ Error loading NER model: {e}")

try:
    if os.path.exists(NER_POS_MODEL_PATH):
        loader.load_ner_pos_model(NER_POS_MODEL_PATH)
        models_loaded['ner_pos'] = True
        print("✓ NER+POS model loaded")
    else:
        print(f"⚠ NER+POS model not found at {NER_POS_MODEL_PATH}")
except Exception as e:
    print(f"✗ Error loading NER+POS model: {e}")

print("\nModels loaded:", models_loaded)


@app.route('/')
def index():
    """Serve the main page"""
    return app.send_static_file('index.html')


@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of available models"""
    return jsonify({
        'available_models': models_loaded,
        'device': str(device)
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions using the models"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        result = {
            'text': text,
            'predictions': {}
        }
        
        # POS Tagging
        if models_loaded['pos']:
            try:
                pos_result = loader.predict_pos(text)
                result['predictions']['pos'] = pos_result
            except Exception as e:
                result['predictions']['pos'] = {'error': str(e)}
        
        # NER without POS
        if models_loaded['ner']:
            try:
                ner_result = loader.predict_ner(text)
                result['predictions']['ner'] = ner_result
            except Exception as e:
                result['predictions']['ner'] = {'error': str(e)}
        
        # NER with POS
        if models_loaded['ner_pos']:
            try:
                # Use predicted POS tags if available
                pos_tags = None
                if 'pos' in result['predictions'] and 'pos_tags' in result['predictions']['pos']:
                    pos_tags = result['predictions']['pos']['pos_tags']
                else:
                    # Use simple fallback POS tagger if main POS model not available
                    try:
                        import nltk
                        from nltk import pos_tag, word_tokenize
                        tokens = text.split()
                        tagged = pos_tag(tokens)
                        pos_tags = [tag for _, tag in tagged]
                    except:
                        # If NLTK not available, use simple heuristic
                        tokens = text.split()
                        pos_tags = ['NN'] * len(tokens)  # Default to noun
                
                ner_pos_result = loader.predict_ner_with_pos(text, pos_tags=pos_tags)
                result['predictions']['ner_pos'] = ner_pos_result
            except Exception as e:
                result['predictions']['ner_pos'] = {'error': str(e)}

        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': models_loaded
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("NER & POS Tagging Web Application")
    print("="*50)
    print(f"\nServer running on http://localhost:5000")
    print("Press Ctrl+C to stop the server\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
