# NER & POS Tagging Web Application

A beautiful, interactive web application for demonstrating Part-of-Speech (POS) tagging and Named Entity Recognition (NER) using BiLSTM-CRF models with FastText embeddings.

![NER & POS Tagging App](https://img.shields.io/badge/NLP-BiLSTM--CRF-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red) ![Flask](https://img.shields.io/badge/Flask-3.0.0-green)

## Features

- 🏷️ **POS Tagging**: Accurate part-of-speech tagging using BiLSTM-CRF with character-level features
- 🎯 **Named Entity Recognition**: Two NER models for comparison:
  - Standard NER model (without POS features)
  - Enhanced NER model (with POS features)
- 🎨 **Premium UI**: Modern, responsive interface with glassmorphism and smooth animations
- 📊 **Comparison View**: Side-by-side comparison of both NER models
- 🌈 **Entity Highlighting**: Color-coded entity types (Person, Organization, Location)
- ⚡ **Real-time Predictions**: Fast inference on CPU or GPU

## Models

The application uses three trained models:

1. **POS Tagger** (`bilstm_crf_fasttext_char.pt`)
   - BiLSTM-CRF architecture
   - FastText word embeddings (300d)
   - Character-level features
   - 46 POS tag classes

2. **NER Model** (`ner_model_best.pt`)
   - BiLSTM-CRF for entity recognition
   - FastText embeddings
   - 7 entity classes (B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC, O)

3. **NER + POS Model** (`ner_pos_model_best.pt`)
   - BiLSTM-CRF with POS tag embeddings
   - Combined word and POS features
   - Improved performance through linguistic features

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd c:\Users\Bagus\Documents\Project_Nanda\nlp2
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model files are present**:
   - `bilstm_crf_fasttext_char.pt`
   - `ner_model_best.pt`
   - `ner_pos_model_best.pt`

   These should already be in the project directory from your training.

> **Note**: You do NOT need the FastText model file (`cc.en.300.bin`) for inference. The embedding weights are already saved in the `.pt` model files.

## Usage

### Starting the Server

Run the Flask application:

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Using the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Enter text in the input field or click on example sentences
3. Click "Analyze Text" to get predictions
4. View results:
   - POS tags for each word
   - NER predictions (toggle between models)
   - Detailed comparison table

### Example Sentences

Try these examples:
- "Apple Inc. is located in California"
- "Barack Obama was the president of the United States"
- "Google headquarters is in Mountain View, California"
- "Microsoft was founded by Bill Gates and Paul Allen"

## API Endpoints

### `GET /`
Serves the main web interface.

### `GET /api/models`
Returns the status of loaded models.

**Response**:
```json
{
  "available_models": {
    "pos": true,
    "ner": true,
    "ner_pos": true
  },
  "device": "cuda"
}
```

### `POST /api/predict`
Makes predictions using all available models.

**Request**:
```json
{
  "text": "Apple Inc. is located in California"
}
```

**Response**:
```json
{
  "text": "Apple Inc. is located in California",
  "predictions": {
    "pos": {
      "tokens": ["Apple", "Inc.", "is", "located", "in", "California"],
      "pos_tags": ["NNP", "NNP", "VBZ", "VBN", "IN", "NNP"]
    },
    "ner": {
      "tokens": ["Apple", "Inc.", "is", "located", "in", "California"],
      "ner_tags": ["B-ORG", "I-ORG", "O", "O", "O", "B-LOC"]
    },
    "ner_pos": {
      "tokens": ["Apple", "Inc.", "is", "located", "in", "California"],
      "pos_tags": ["NNP", "NNP", "VBZ", "VBN", "IN", "NNP"],
      "ner_tags": ["B-ORG", "I-ORG", "O", "O", "O", "B-LOC"]
    }
  }
}
```

### `GET /api/health`
Health check endpoint.

## Project Structure

```
nlp2/
├── app.py                          # Flask backend server
├── model_loader.py                 # Model loading and prediction utilities
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── static/                         # Frontend files
│   ├── index.html                 # Main HTML page
│   ├── style.css                  # Premium styling
│   └── script.js                  # JavaScript functionality
├── bilstm_crf_fasttext_char.pt    # POS tagging model
├── ner_model_best.pt              # NER model (without POS)
└── ner_pos_model_best.pt          # NER model (with POS)
```

## Architecture

### Backend (Flask)
- **Model Loading**: Loads all three models at startup
- **Prediction Pipeline**: Tokenizes input, converts to indices, runs inference
- **API Endpoints**: REST API for model predictions

### Frontend (HTML/CSS/JavaScript)
- **Modern UI**: Glassmorphism, gradients, animations
- **Interactive**: Real-time predictions, model comparison
- **Responsive**: Works on desktop and mobile devices

### Models (BiLSTM-CRF)
- **POS Tagger**: Word + character embeddings → BiLSTM → CRF
- **NER**: Word embeddings → BiLSTM → CRF
- **NER+POS**: Word + POS embeddings → BiLSTM → CRF

## Entity Types

- **PER** (Person): Names of people
- **ORG** (Organization): Companies, institutions, organizations
- **LOC** (Location): Cities, countries, locations
- **O** (Other): Non-entity tokens

## Performance

The models achieve the following performance on the test set:

- **POS Tagger**: ~97% accuracy
- **NER Model**: ~68% F1 score
- **NER+POS Model**: ~68% F1 score (with improved entity recognition)

## Troubleshooting

### Models not loading
- Ensure all `.pt` model files are in the project directory
- Check that the model files are not corrupted
- Verify you have enough RAM/VRAM for loading models

### Server won't start
- Check if port 5000 is available
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+)

### Predictions are slow
- Models will run faster on GPU if CUDA is available
- First prediction may be slower due to model warmup
- Consider reducing input text length for faster inference

## Technologies Used

- **Backend**: Flask, PyTorch, torchCRF
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **ML**: BiLSTM-CRF, FastText embeddings
- **UI**: Glassmorphism, CSS animations, responsive design

## License

This project is for educational and demonstration purposes.

## Acknowledgments

- FastText embeddings by Facebook AI Research
- BiLSTM-CRF architecture for sequence labeling
- Universal Dependencies English Web Treebank dataset

---

**Built with ❤️ using PyTorch and Flask**
