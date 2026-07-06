# 🧠 SentimentAI — Sentiment Analysis Web App
### Final Year College Project

A machine learning web application that detects the **sentiment** (Positive / Neutral / Negative)
of any text using Natural Language Processing (NLP).

---

## 📁 Folder Structure

```
finalYear/
├── app.py                  ← Flask web server (main entry point)
├── train_model.py          ← Script to train the ML model
├── requirements.txt        ← Python package list
├── README.md               ← This file
├── model/
│   ├── sentiment_model.pkl ← Trained ML model (auto-generated)
│   ├── vectorizer.pkl      ← TF-IDF Vectorizer (auto-generated)
│   └── preprocessor.pkl    ← Text Preprocessor (auto-generated)
└── templates/
    └── index.html          ← Frontend UI (HTML + CSS + JavaScript)
```

---

## 🛠️ Technologies Used

| Component     | Technology                          |
|---------------|-------------------------------------|
| Backend       | Python 3.8+ / Flask                 |
| ML Model      | scikit-learn (Logistic Regression)  |
| NLP           | NLTK, TextBlob, TF-IDF Vectorizer   |
| Frontend      | HTML5, CSS3, Vanilla JavaScript     |
| API Style     | REST API (JSON)                     |

---

## ⚙️ Installation & Setup

### Step 1 — Make sure Python is installed
```bash
python --version
# Should show Python 3.8 or higher
```

### Step 2 — (Optional but recommended) Create a virtual environment
```bash
# Create
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install all required packages
```bash
pip install -r requirements.txt
```

> ⚠️ If `textblob` install succeeds but you get errors at runtime, run:
> ```bash
> python -m textblob.download_corpora
> ```

### Step 4 — Train the ML model (only needed once)
```bash
python train_model.py
```
This will:
- Load 90 training samples (30 Positive, 30 Negative, 30 Neutral)
- Train 3 models (Logistic Regression, SVM, Naive Bayes)
- Pick the best one automatically
- Save model files inside the `model/` folder

Expected output:
```
[1/5] Loading training data...   Total samples: 90
[2/5] Preprocessing text...
[3/5] Creating TF-IDF Vectorizer...
[4/5] Training models...
      Logistic Regression    Acc: 1.0000  F1: 1.0000
      LinearSVC              Acc: 1.0000  F1: 1.0000
      Naive Bayes            Acc: 0.9333  F1: 0.9333
✅ TRAINING COMPLETE!
```

### Step 5 — Run the web app
```bash
python app.py
```

### Step 6 — Open in browser
```
http://localhost:5000
```

---

## 🌐 API Endpoints

### `POST /api/analyze` — Analyze single text
**Request:**
```json
{ "text": "This product is absolutely amazing!" }
```
**Response:**
```json
{
  "success": true,
  "sentiment": "Positive",
  "prediction": 2,
  "polarity": 0.625,
  "subjectivity": 0.6,
  "confidence": { "positive": 95.2, "neutral": 3.1, "negative": 1.7 },
  "stats": { "word_count": 6, "char_count": 38, "sent_count": 1 },
  "processing_time": 12.4
}
```

### `POST /api/batch` — Analyze multiple texts (up to 50)
**Request:**
```json
{ "texts": ["Great product!", "Terrible experience", "It was okay"] }
```

### `GET /api/health` — Check if server and model are running
**Response:**
```json
{ "status": "healthy", "model_loaded": true, "version": "1.0.0" }
```

---

## 🐛 Bugs Fixed (from original code)

| # | File | Line | Bug | Fix |
|---|------|------|-----|-----|
| 1 | `requirements.txt` | — | Pinned old versions caused install failures on Python 3.12+ | Changed to flexible version ranges (>=) |
| 2 | `index.html` | 1011 | `event.currentTarget` used implicit global `event` — breaks in Firefox & strict mode | Changed `switchTab(tab)` to `switchTab(tab, btn)` and pass `this` from onclick |
| 3 | `index.html` | 727–729 | `onclick="switchTab('analyze')"` never passed the clicked button element | Updated to `onclick="switchTab('analyze', this)"` |
| 4 | `index.html` | 1313 | Missing `</html>` closing tag | Added `</html>` at end of file |
| 5 | `app.py` | 136, 187 | `preprocessor.clean_text()` called without verifying `hasattr` | Added `hasattr(preprocessor, 'clean_text')` guard |
| 6 | `app.py` | 11–16 | `punkt_tab` NLTK resource missing (required by NLTK >= 3.9) | Added `punkt_tab` to the download list |

---

## 🎓 How It Works (Simple Explanation)

1. **User types text** into the web page
2. **JavaScript sends** the text to Flask via a POST request
3. **Flask preprocesses** the text (lowercase, remove punctuation, lemmatize words)
4. **TF-IDF Vectorizer** converts words into numbers the model understands
5. **ML Model predicts** whether the text is Positive (2), Neutral (1), or Negative (0)
6. **TextBlob** adds polarity (-1 to +1) and subjectivity (0 to 1) scores
7. **Result is sent back** as JSON and displayed beautifully in the UI

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'flask'` | Run `pip install -r requirements.txt` |
| `Model not loaded` on the webpage | Run `python train_model.py` first |
| `Failed to load model: ... incompatible` | Delete `model/*.pkl` files and re-run `python train_model.py` |
| Port 5000 already in use | Change `port=5000` to `port=5001` in `app.py` |
| Tabs not switching properly | Make sure you're using the fixed `index.html` |
