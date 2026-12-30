<div align="center">

<!-- Project Banner -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4F46E5,50:7C3AED,100:EC4899&height=210&section=header&text=EmotionSense%20AI&fontSize=54&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Real-Time%20Emotion%20Prediction%20using%20Natural%20Language%20Processing&descAlignY=58&descSize=18" alt="EmotionSense AI Banner" width="100%" />

# 🎭 EmotionSense AI

**Production-Ready NLP Web Application & REST API for Real-Time Human Emotion Classification**

<!-- Badges -->
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLP](https://img.shields.io/badge/Domain-NLP%20%26%20Text%20Classification-6366F1?style=for-the-badge)](https://github.com/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-TF--IDF%20%2B%20LinearSVC-10B981?style=for-the-badge)](https://github.com/)
[![GitHub](https://img.shields.io/badge/GitHub-Portfolio%20Ready-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)
[![Open Source](https://img.shields.io/badge/Open%20Source-%E2%9D%A4-EC4899?style=for-the-badge)](https://github.com/)

[Live Demo Preview](#-demo-images) · [Architecture](#-architecture-diagram) · [API Docs](#-api-documentation) · [Results](#-results) · [Quick Start](#-how-to-run)

</div>

---

## 📖 Project Overview

**EmotionSense AI** is an end-to-end, production-structured Natural Language Processing (NLP) web application that detects human emotions from free-form text in real time. Built to bridge data science experimentation and production software engineering, the project transforms an NLP training workflow into modular Python packages (`src/`), serialized scikit-learn artifacts (`model/`), a fault-tolerant Flask REST API (`app.py`), and a modern glassmorphism web interface (`templates/`, `static/`).

Given any sentence, journal entry, social post, or customer message, EmotionSense AI classifies it across **six core emotions** — **Joy 😊, Sadness 😢, Anger 😠, Fear 😨, Love ❤️, and Surprise 😲** — returning calibrated confidence scores, dynamic visual progress bars, and full multi-class probability distributions in milliseconds without retraining at runtime.

---

## 🌟 Project Highlights

| Dimension | Implementation Detail | Engineering Value |
| :--- | :--- | :--- |
| **Modular Architecture** | Separated into `preprocess.py`, `train.py`, `predict.py`, `utils.py`, and `app.py` | Clean separation of concerns; testable and maintainable |
| **Zero-Retrain Serving** | Pre-trained `.pkl` artifacts loaded once via singleton factory at Flask startup | Sub-10ms inference latency and stateless API scaling |
| **Negation-Safe NLP** | Contraction expansion (`didn't` → `did not`) & negation-preserving stopword filtering | Prevents sentiment inversion on critical phrases |
| **Model Benchmarking** | Automated stratified 80/20 evaluation across 4 classifiers (`90.84%` accuracy) | Reproducible, metric-driven model selection |
| **Interactive Glass UI** | Responsive light/dark theme, Enter-to-predict, copy result, session history | Recruiter-grade UX across desktop and mobile devices |
| **Defensive Validation** | Handles empty, short, symbol-only, oversized, malformed JSON, and 404/405/500 errors | Production-safe API and graceful user feedback |

---

## ✨ Features

| Category | Feature | Description |
| :--- | :--- | :--- |
| **NLP & ML Core** | TF-IDF `(1, 2)`-Gram Pipeline | Captures unigrams and contextual bigrams (`not happy`, `feel lonely`) across `14,376` features |
| **NLP & ML Core** | Calibrated Probability Scoring | `CalibratedLinearSVC` outputs calibrated probabilities across all 6 emotion classes |
| **Web Interface** | Glassmorphism Design & Dark Mode | Translucent cards, smooth hover animations, and persistent `localStorage` theme toggle |
| **Confidence Visuals** | Dynamic Progress Bar & Color Tiers | Green (`>=75%`), Amber (`50–74%`), Red (`<50%`) plus full 6-class probability bars |
| **Productivity UX** | Keyboard & Session Controls | Character/word counter, typing hero banner, `Enter` to predict, copy result, session history |
| **Backend API** | REST & Health Endpoints | `/predict`, `/api/predict`, `/about`, and `/api/health` with structured JSON responses |

---

## 🎬 Demo Images

<div align="center">
  <img src="docs/demo.gif" alt="EmotionSense AI Real-Time Demo" width="88%" />
</div>

---

## 📸 Screenshots

| Home Page (Light Glassmorphism) | Prediction Result & Confidence Bar |
| :---: | :---: |
| <img src="static/screenshots/home_page.png" alt="Home Page" width="100%" /> | <img src="static/screenshots/prediction_result.png" alt="Prediction Result" width="100%" /> |

| Dark Mode Interface | Responsive Mobile View |
| :---: | :---: |
| <img src="static/screenshots/dark_mode.png" alt="Dark Mode" width="100%" /> | <img src="static/screenshots/mobile_view.png" alt="Mobile View" width="70%" /> |

| Multi-Class Probability Example | Model Pipeline Overview |
| :---: | :---: |
| <img src="static/screenshots/prediction_example.png" alt="Prediction Example" width="100%" /> | <img src="docs/model_pipeline.png" alt="Model Pipeline" width="100%" /> |

| System Architecture | End-to-End Workflow |
| :---: | :---: |
| <img src="docs/architecture.png" alt="Architecture Diagram" width="100%" /> | <img src="docs/workflow.png" alt="Workflow Diagram" width="100%" /> |

---

## 🏛 Architecture Diagram

EmotionSense AI decouples offline experimentation/training from online Flask inference so that the web server loads serialized artifacts once at startup and serves predictions deterministically.

<div align="center">
  <img src="docs/architecture.png" alt="EmotionSense AI System Architecture" width="95%" />
</div>

---

## 🔄 Workflow Diagram

```text
User ──▶ Frontend UI ──▶ Flask (/predict) ──▶ Preprocessing ──▶ TF-IDF Vectorizer ──▶ ML Model ──▶ Label Decoder ──▶ Animated Frontend Result
```

<div align="center">
  <img src="docs/workflow.png" alt="EmotionSense AI Request Workflow" width="95%" />
</div>

---

## 📊 Dataset Information

The model is trained on **`data/train.txt`**, a labeled corpus of **16,000 English text expressions** formatted as `text;emotion` across 6 emotion categories (`12,800` stratified training samples / `3,200` stratified test samples):

| Emotion | Emoji | Sample Count | Share (%) | Description |
| :--- | :---: | :---: | :---: | :--- |
| **Joy** | 😊 | `5,362` | `33.51%` | Happiness, excitement, gratitude, and positive energy |
| **Sadness** | 😢 | `4,666` | `29.16%` | Sorrow, disappointment, loneliness, or emotional pain |
| **Anger** | 😠 | `2,159` | `13.49%` | Frustration, irritation, outrage, or resentment |
| **Fear** | 😨 | `1,937` | `12.11%` | Anxiety, worry, nervousness, or apprehension |
| **Love** | ❤️ | `1,304` | `8.15%` | Affection, warmth, care, tenderness, and admiration |
| **Surprise** | 😲 | `572` | `3.58%` | Astonishment, amazement, shock, or unexpected wonder |
| **Total** | 🎭 | **`16,000`** | **`100.0%`** | **Stratified 80 / 20 Train-Test Split** |

---

## 🧪 Model Pipeline

<div align="center">
  <img src="docs/model_pipeline.png" alt="EmotionSense AI Model Pipeline" width="95%" />
</div>

1. **Text Ingestion & Validation (`src/utils.py`, `src/preprocess.py`)**: Rejects empty, overly short (`< 3` chars), symbol-only, or oversized (`> 5000` chars) inputs.
2. **Contraction Expansion & Cleaning**: Expands contractions (`didn't` → `did not`, `i'm` → `i am`), removes URLs/HTML/non-alphabetic noise, normalizes elongated characters, and removes neutral stopwords while **preserving negation words** (`not`, `no`, `never`).
3. **TF-IDF Feature Extraction**: `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95)` yielding **14,376** informative features.
4. **Classifier Benchmarking & Selection (`src/train.py`)**: Benchmarks `CalibratedLinearSVC`, `ComplementNB`, `LogisticRegression`, and `MultinomialNB`, automatically persisting the top performer (`CalibratedLinearSVC`).
5. **Serialization (`model/`)**: Persists `emotion_model.pkl`, `tfidf_vectorizer.pkl`, and `label_encoder.pkl` using `joblib`.

---

## 📈 Results

### Model Performance Table (Stratified 80/20 Validation Split — 3,200 Test Samples)

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 | Training Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CalibratedLinearSVC** | **90.84%** | **90.87%** | **90.84%** | **90.85%** | **87.49%** | `0.69s` | ✅ **Production** |
| ComplementNB | 89.75% | 89.71% | 89.75% | 89.72% | 86.27% | `0.01s` | Benchmarked |
| LogisticRegression | 89.50% | 89.50% | 89.50% | 89.34% | 85.59% | `4.11s` | Benchmarked |
| MultinomialNB | 77.22% | 81.30% | 77.22% | 74.10% | 60.06% | `0.01s` | Benchmarked |

### Per-Class Classification Report (`CalibratedLinearSVC`)

| Emotion Class | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| **Sadness** 😢 | `94.65%` | `94.75%` | `94.70%` | `933` |
| **Joy** 😊 | `92.04%` | `92.82%` | `92.43%` | `1,072` |
| **Anger** 😠 | `91.85%` | `88.66%` | `90.22%` | `432` |
| **Fear** 😨 | `88.60%` | `88.37%` | `88.49%` | `387` |
| **Love** ❤️ | `78.75%` | `82.38%` | `80.52%` | `261` |
| **Surprise** 😲 | `80.73%` | `76.52%` | `78.57%` | `115` |

---

## 🛠 Technologies Used

| Layer | Technology | Version | Purpose |
| :--- | :--- | :---: | :--- |
| **Language** | Python | `3.13` | Core application & ML runtime |
| **Backend Framework** | Flask & Werkzeug | `3.1.3` | Web routing, REST API & error handling |
| **WSGI Servers** | Waitress / Gunicorn | `3.0.2` / `27.0.1` | Production serving on Windows & Linux |
| **NLP & ML** | Scikit-Learn & SciPy | `1.10.0` / `1.18.1` | TF-IDF vectorization & calibrated SVM classification |
| **Data Processing** | Pandas & NumPy | `3.1.2` / `2.6.0` | Dataset loading, stratification & numerical ops |
| **Serialization** | Joblib | `1.6.0` | Compressed `.pkl` model & encoder persistence |
| **Frontend** | HTML5, CSS3, Vanilla JS | Modern ES6+ | Glassmorphism UI, dark mode, session history |
| **Diagrams & Assets** | Pillow & Matplotlib | `13.0.0` / `3.11.2` | Architecture diagrams & demo visuals |

---

## 📁 Project Structure

```text
EmotionSense-AI/
│
├── app.py                        # Flask application factory, web routes & REST API
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # Portfolio-grade project documentation
├── LICENSE                       # MIT License
├── .gitignore                    # Git exclusions (venv, caches, checkpoints, temp pickles)
│
├── model/                        # Serialized production ML artifacts
│   ├── emotion_model.pkl         # Trained CalibratedLinearSVC classifier
│   ├── tfidf_vectorizer.pkl      # Fitted (1,2)-gram TF-IDF vectorizer
│   └── label_encoder.pkl         # Fitted 6-class LabelEncoder
│
├── notebook/
│   └── Emotions-NLP.ipynb        # EDA, preprocessing experiments & training notebook
│
├── data/
│   └── train.txt                 # 16,000 labeled emotion text records (`text;emotion`)
│
├── src/                          # Modular NLP & ML Python package
│   ├── train.py                  # Training, benchmarking & artifact export script
│   ├── predict.py                # Cached EmotionPredictor inference engine
│   ├── preprocess.py             # Text cleaning, contraction expansion & data loader
│   └── utils.py                  # Config paths, input validation & emotion metadata
│
├── static/
│   ├── css/style.css             # Responsive glassmorphism & dark-mode stylesheet
│   ├── js/app.js                 # AJAX predictions, progress bars, history & shortcuts
│   ├── images/                   # UI image assets
│   └── screenshots/              # README UI previews
│
├── templates/
│   ├── index.html                # Interactive emotion prediction homepage
│   └── about.html                # Architecture, benchmarks & API reference page
│
├── docs/
│   ├── architecture.png          # System architecture diagram
│   ├── workflow.png              # Request-to-prediction workflow diagram
│   ├── model_pipeline.png        # ML training & evaluation pipeline diagram
│   └── demo.gif                  # Animated application preview
│
└── assets/
    └── model_metrics.json        # Exported benchmark & classification report metrics
```

### Folder Structure Table

| Path | Role | Contents |
| :--- | :--- | :--- |
| `src/` | Core ML/NLP Package | Reusable modules for preprocessing, training, inference, and utilities |
| `model/` | Model Registry | Serialized `.pkl` classifier, TF-IDF vectorizer, and label encoder |
| `data/` | Dataset Directory | Labeled training dataset (`train.txt`) |
| `notebook/` | Experimentation | Jupyter notebook (`Emotions-NLP.ipynb`) for EDA and prototyping |
| `templates/` | Jinja2 Templates | `index.html` and `about.html` web views |
| `static/` | Frontend Assets | CSS design system, interactive JS controller, and UI screenshots |
| `docs/` | Documentation Visuals | Architecture, workflow, model pipeline PNGs, and demo GIF |
| `assets/` | Evaluation Outputs | Machine-readable benchmark and classification metrics JSON |

---

## ⚙️ Installation & Requirements

### Prerequisites
- **Python 3.10+** (verified on Python `3.13.9`)
- `pip` package manager

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/EmotionSense-AI.git
cd EmotionSense-AI

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. (Optional) Re-train & Benchmark Models
Pre-trained `.pkl` artifacts are already included in `model/`. To re-train from scratch and update `model/` and `assets/model_metrics.json`:

```bash
python -m src.train
```

### 2. Start the Flask Development Server

```bash
python app.py
```

Open your browser at `http://127.0.0.1:5000`.

### 3. Production WSGI Serving

```bash
# Windows (Waitress)
waitress-serve --host=0.0.0.0 --port=5000 app:app

# Linux / macOS (Gunicorn)
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

## 🔌 API Documentation

### API Endpoints Table

| Method | Endpoint | Content-Type | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/` | `text/html` | Renders the interactive EmotionSense AI homepage |
| `GET` | `/about` | `text/html` | Displays system architecture, dataset stats, and benchmarks |
| `POST` | `/predict` | `application/json` / form | Predicts emotion for web UI AJAX or HTML form submission |
| `POST` | `/api/predict` | `application/json` | Stateless JSON API returning emotion, confidence & probabilities |
| `GET` | `/api/health` | `application/json` | Health check confirming serialized model artifacts are loaded |

### Example Request (`POST /api/predict`)

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I just received my dream AI engineering offer and I am thrilled!"}'
```

### Example Success Response (`200 OK`)

```json
{
  "success": true,
  "data": {
    "emotion": "joy",
    "label": "Joy",
    "emoji": "😊",
    "color": "#F59E0B",
    "description": "Happiness, excitement, gratitude, and positive energy.",
    "confidence": 96.42,
    "confidence_level": "high",
    "confidence_label": "High Confidence",
    "confidence_color": "#10B981",
    "probability": 0.9642,
    "probabilities": [
      {"emotion": "joy", "label": "Joy", "emoji": "😊", "color": "#F59E0B", "probability": 96.42},
      {"emotion": "love", "label": "Love", "emoji": "❤️", "color": "#EC4899", "probability": 1.68},
      {"emotion": "surprise", "label": "Surprise", "emoji": "😲", "color": "#10B981", "probability": 0.91},
      {"emotion": "sadness", "label": "Sadness", "emoji": "😢", "color": "#3B82F6", "probability": 0.48},
      {"emotion": "anger", "label": "Anger", "emoji": "😠", "color": "#EF4444", "probability": 0.31},
      {"emotion": "fear", "label": "Fear", "emoji": "😨", "color": "#8B5CF6", "probability": 0.20}
    ],
    "processed_text": "received dream ai engineering offer thrilled",
    "char_count": 64,
    "word_count": 11,
    "inference_time_ms": 2.45
  }
}
```

### Example Validation Error (`400 Bad Request`)

```json
{
  "success": false,
  "error": "Please enter meaningful words rather than only symbols or numbers."
}
```

---

## 💬 Prediction Examples

| Input Text | Predicted Emotion | Confidence | Visual Bar |
| :--- | :---: | :---: | :--- |
| *"I just received my dream AI engineering offer and I am thrilled!"* | 😊 **Joy** | `~96%` | `██████████` |
| *"I feel lonely and heartbroken after everything fell apart today."* | 😢 **Sadness** | `~95%` | `██████████` |
| *"I am furious about how unfairly the entire team was treated!"* | 😠 **Anger** | `~91%` | `█████████░` |
| *"My hands are shaking because I am terrified of what happens next."* | 😨 **Fear** | `~92%` | `█████████░` |
| *"I deeply appreciate your warmth, patience, and kindness every day."* | ❤️ **Love** | `~85%` | `████████░░` |
| *"Wait, what?! I never expected this huge surprise party at all!"* | 😲 **Surprise** | `~84%` | `████████░░` |

---

## 🔮 Future Improvements

- [ ] **Transformer Fine-Tuning**: Add optional DistilBERT / RoBERTa inference backend alongside lightweight TF-IDF mode.
- [ ] **Explainable AI (XAI)**: Highlight top TF-IDF n-gram token attributions contributing to each emotion prediction.
- [ ] **Batch CSV Upload**: Support bulk customer-feedback emotion scoring with downloadable analytics reports.
- [ ] **Docker & CI/CD**: Add `Dockerfile`, `docker-compose.yml`, and GitHub Actions automated `pytest` + linting workflow.
- [ ] **Multilingual Support**: Extend preprocessing and classification beyond English expressions.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-enhancement`)
3. Commit your changes (`git commit -m "Add amazing enhancement"`)
4. Push to the branch (`git push origin feature/amazing-enhancement`)
5. Open a Pull Request

---

## 🙌 Acknowledgements

- Dataset inspired by the classic English **Emotions NLP Corpus** (`16,000` labeled expressions across 6 emotions).
- Built with [Scikit-Learn](https://scikit-learn.org/), [Flask](https://flask.palletsprojects.com/), and modern Web standards.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for full details.

---

## 👤 Author & Support

**Built with ❤️ for AI Engineering & Data Science**

- **GitHub**: [`github.com/<your-username>`](https://github.com/)
- **LinkedIn**: [`linkedin.com/in/<your-profile>`](https://www.linkedin.com/)
- **Support**: Open an issue in the repository for bug reports, questions, or deployment help.

---

## ⭐ Star This Repository

If **EmotionSense AI** helped you learn NLP deployment or inspired your portfolio project, please consider giving it a **Star ⭐** on GitHub!
