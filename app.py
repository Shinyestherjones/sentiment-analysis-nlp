from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import os
import re
import nltk
import numpy as np
from textblob import TextBlob
import time

# ── FIX 1: Download all required NLTK data including punkt_tab (needed in NLTK >= 3.9)
for resource in ['corpora/stopwords', 'corpora/wordnet', 'tokenizers/punkt', 'tokenizers/punkt_tab']:
    try:
        nltk.data.find(resource)
    except LookupError:
        pkg = resource.split('/')[-1]
        print(f"Downloading NLTK data: {pkg}")
        nltk.download(pkg, quiet=True)

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

MODEL_PATH       = 'model/sentiment_model.pkl'
VECTORIZER_PATH  = 'model/vectorizer.pkl'
PREPROCESSOR_PATH= 'model/preprocessor.pkl'

model        = None
vectorizer   = None
preprocessor = None

def load_model():
    global model, vectorizer, preprocessor
    print("\n" + "="*50)
    print("Checking model files...")
    print("="*50)

    if not os.path.exists('model'):
        print("❌ 'model' folder not found!")
        print("➡️  Run: python train_model.py")
        return False

    if not all([os.path.exists(MODEL_PATH),
                os.path.exists(VECTORIZER_PATH),
                os.path.exists(PREPROCESSOR_PATH)]):
        print("❌ Model files missing!")
        print("➡️  Run: python train_model.py")
        return False

    try:
        print("Loading model files...")
        model        = joblib.load(MODEL_PATH)
        vectorizer   = joblib.load(VECTORIZER_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        print("✅ Model loaded successfully!")
        print("="*50 + "\n")
        return True
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("➡️  The saved .pkl files may be from a different Python/sklearn version.")
        print("➡️  Re-run: python train_model.py  to regenerate them.")
        print("="*50 + "\n")
        return False

model_loaded = load_model()

LABEL_MAP = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
COLOR_MAP  = {0: '#ef4444', 1: '#f59e0b', 2: '#22c55e'}

def get_textblob_sentiment(text):
    try:
        blob = TextBlob(text)
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    except:
        return 0.0, 0.5

def get_word_stats(text):
    words      = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_word_len = round(sum(len(w) for w in words) / max(word_count, 1), 2)
    sentences  = re.split(r'[.!?]+', text)
    sent_count = len([s for s in sentences if s.strip()])
    return {
        'word_count'  : word_count,
        'char_count'  : char_count,
        'avg_word_len': avg_word_len,
        'sent_count'  : sent_count
    }

def get_confidence_scores(text_vec):
    try:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(text_vec)[0]
            return {
                'negative': round(float(proba[0]) * 100, 2),
                'neutral' : round(float(proba[1]) * 100, 2),
                'positive': round(float(proba[2]) * 100, 2),
            }
        else:
            prediction = model.predict(text_vec)[0]
            scores = {'negative': 10.0, 'neutral': 10.0, 'positive': 10.0}
            scores[LABEL_MAP[prediction].lower()] = 80.0
            return scores
    except:
        return {'negative': 33.33, 'neutral': 33.33, 'positive': 33.34}

def get_key_phrases(text):
    positive_words = ['amazing','excellent','wonderful','fantastic','great','love','best',
                      'perfect','outstanding','brilliant','superb','incredible','happy',
                      'satisfied','recommend']
    negative_words = ['terrible','awful','horrible','worst','hate','disappointed','broken',
                      'useless','bad','poor','disgusting','dreadful','failure','waste','regret']
    text_lower = text.lower()
    found_pos  = [w for w in positive_words if w in text_lower]
    found_neg  = [w for w in negative_words if w in text_lower]
    return {'positive_keywords': found_pos[:5], 'negative_keywords': found_neg[:5]}

# ── ROUTES ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST', 'OPTIONS'])
def analyze():
    if request.method == 'OPTIONS':
        return '', 200

    start_time = time.time()

    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400

        text = data.get('text', '').strip()
        if not text:
            return jsonify({'error': 'Text cannot be empty'}), 400
        if len(text) > 5000:
            return jsonify({'error': 'Text too long. Max 5000 characters.'}), 400

        if model is None or vectorizer is None:
            return jsonify({'error': 'Model not loaded. Run: python train_model.py'}), 500

        # ── FIX 2: Safer preprocessor call with explicit attribute check
        if preprocessor is not None and hasattr(preprocessor, 'clean_text'):
            cleaned = preprocessor.clean_text(text)
        else:
            cleaned = text.lower()

        text_vec   = vectorizer.transform([cleaned])
        prediction = int(model.predict(text_vec)[0])
        label      = LABEL_MAP[prediction]
        color      = COLOR_MAP[prediction]

        confidence          = get_confidence_scores(text_vec)
        polarity, subjectivity = get_textblob_sentiment(text)
        stats               = get_word_stats(text)
        phrases             = get_key_phrases(text)
        proc_time           = round((time.time() - start_time) * 1000, 2)

        return jsonify({
            'success'        : True,
            'text'           : text,
            'sentiment'      : label,
            'prediction'     : prediction,
            'color'          : color,
            'icon'           : label.lower(),
            'confidence'     : confidence,
            'polarity'       : round(polarity, 4),
            'subjectivity'   : round(subjectivity, 4),
            'stats'          : stats,
            'key_phrases'    : phrases,
            'processing_time': proc_time,
            'cleaned_text'   : cleaned
        })

    except Exception as e:
        print(f"Analysis error: {str(e)}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/api/batch', methods=['POST', 'OPTIONS'])
def batch_analyze():
    if request.method == 'OPTIONS':
        return '', 200

    data  = request.get_json()
    texts = data.get('texts', [])

    if not texts:
        return jsonify({'error': 'No texts provided'}), 400
    if len(texts) > 50:
        return jsonify({'error': 'Max 50 texts per batch'}), 400

    results = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        try:
            if preprocessor is not None and hasattr(preprocessor, 'clean_text'):
                cleaned = preprocessor.clean_text(text)
            else:
                cleaned = text.lower()
            text_vec   = vectorizer.transform([cleaned])
            pred       = int(model.predict(text_vec)[0])
            polarity, _ = get_textblob_sentiment(text)
            results.append({
                'text'      : text[:100] + '...' if len(text) > 100 else text,
                'sentiment' : LABEL_MAP[pred],
                'polarity'  : round(polarity, 4),
                'prediction': pred
            })
        except:
            results.append({'text': text, 'sentiment': 'Error', 'polarity': 0, 'prediction': -1})

    sentiments = [r['prediction'] for r in results if r['prediction'] >= 0]
    summary = {
        'total'      : len(results),
        'positive'   : sentiments.count(2),
        'neutral'    : sentiments.count(1),
        'negative'   : sentiments.count(0),
        'avg_polarity': round(float(np.mean([r['polarity'] for r in results])), 4) if results else 0
    }

    return jsonify({'success': True, 'results': results, 'summary': summary})


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status'      : 'healthy',
        'model_loaded': model is not None,
        'version'     : '1.0.0'
    })


if __name__ == '__main__':
    print("\n🚀 Starting Flask Server...")
    print("📍 Open: http://localhost:5000")
    print("📍 Or:   http://127.0.0.1:5000\n")

    if not model_loaded:
        print("⚠️  WARNING: Model not loaded!")
        print("➡️  Run: python train_model.py\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
