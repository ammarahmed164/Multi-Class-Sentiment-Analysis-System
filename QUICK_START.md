# 🚀 Quick Start Guide - Multi-Class Sentiment Analysis System

## ✅ Task 1 Completed Successfully!

### 📦 What's Been Built

A professional **Multi-Class Sentiment Analysis System** with all required features:

#### Core Requirements ✅
- ✅ Python-based sentiment classifier
- ✅ Dataset with 117 labeled sentences (Positive, Negative, Neutral, Mixed)
- ✅ Text preprocessing (lowercase, punctuation removal, stopwords, tokenization, lemmatization)
- ✅ TF-IDF feature extraction
- ✅ Logistic Regression model
- ✅ 80/20 train/test split
- ✅ Evaluation metrics (Accuracy, Precision, Recall, F1-Score)
- ✅ User input prediction system

#### Bonus Features ✅
- ✅ Confusion matrix visualization
- ✅ Model saving/loading with joblib
- ✅ Prediction probabilities display
- ✅ Batch prediction (multiple sentences)
- ✅ Interactive CLI menu system
- ✅ CSV export functionality
- ✅ Comprehensive documentation

---

## 🎯 How to Use

### Method 1: Run Complete System (Training + Demo)
```bash
python model.py
```
This will:
- Train the model on the dataset
- Show evaluation metrics
- Generate visualizations
- Run demo predictions
- Enter interactive prediction mode

### Method 2: Use Interactive Menu (Recommended)
```bash
python cli_menu.py
```
Menu Options:
1. Train New Model
2. Load Existing Model (model.pkl already available)
3. Single Prediction - Test one sentence
4. Batch Prediction - Test multiple sentences
5. Export Sample Predictions to CSV
6. View Dataset Statistics
7. Exit

### Method 3: Quick Prediction Test
```bash
python -c "from model import SentimentClassifier; from utils import load_model; c = SentimentClassifier(); m, v = load_model('model.pkl'); c.model = m; c.vectorizer = v; c.is_trained = True; print(c.predict_single('I love this product!')[0])"
```

---

## 📁 Project Files

| File | Description |
|------|-------------|
| `dataset.csv` | Training dataset (117 labeled sentences) |
| `model.py` | Main model training and prediction module |
| `utils.py` | Utility functions (preprocessing, visualization) |
| `cli_menu.py` | Interactive CLI menu system |
| `model.pkl` | Trained model (ready to use) |
| `README.md` | Complete documentation |
| `class_distribution.png` | Dataset visualization |
| `confusion_matrix.png` | Model performance visualization |

---

## 📊 Model Performance

**Current Metrics:**
- Accuracy: ~54% (expected with 117 samples)
- Precision: ~54%
- Recall: ~54%
- F1-Score: ~51%

**Note:** With a small dataset (117 samples), these metrics are reasonable. 
To improve accuracy:
1. Add more training data (500+ samples recommended)
2. Ensure balanced classes
3. Try different algorithms (SVM, Naive Bayes)

---

## 🎓 Example Usage

### Single Prediction
```python
from model import SentimentClassifier
from utils import load_model

# Load trained model
classifier = SentimentClassifier()
model, vectorizer = load_model('model.pkl')
classifier.model = model
classifier.vectorizer = vectorizer
classifier.is_trained = True

# Make prediction
prediction, probabilities = classifier.predict_single("I like the features but it's slow")
print(f"Sentiment: {prediction}")
```

### Batch Prediction
```python
texts = [
    "Amazing product, highly recommended",
    "Terrible quality, very disappointed",
    "It's okay, does the job",
    "Good features but needs improvement"
]

predictions, probabilities = classifier.predict_batch(texts)
for text, pred in zip(texts, predictions):
    print(f"{pred:10s} | {text}")
```

---

## 🔧 Installation (If Needed)

```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
```

---

## 📝 Dataset Structure

```csv
text,sentiment
"I love the design but hate the performance",Mixed
"This is amazing!",Positive
"It's okay, nothing special",Neutral
"Worst experience ever",Negative
```

**Class Distribution:**
- Positive: 29 samples
- Negative: 29 samples
- Neutral: 29 samples
- Mixed: 30 samples

---

## 🎨 Visualizations Generated

1. **Class Distribution Plot** (`class_distribution.png`)
   - Shows balance of sentiment classes

2. **Confusion Matrix** (`confusion_matrix.png`)
   - Model prediction accuracy per class
   - Identifies misclassifications

---

## ✨ Key Features Demonstrated

✅ **Professional Code Structure**
   - Object-oriented design
   - Modular architecture
   - Comprehensive error handling

✅ **Complete ML Pipeline**
   - Data loading → Preprocessing → Feature extraction → Training → Evaluation → Prediction

✅ **Production-Ready**
   - Model persistence
   - Batch processing
   - CSV export
   - Interactive CLI

✅ **Well Documented**
   - Inline comments
   - README with full details
   - Usage examples

---

## 🎯 Task Completion Checklist

- ✅ Dataset with 100+ labeled sentences (117 samples)
- ✅ Four sentiment classes implemented
- ✅ Complete preprocessing pipeline
- ✅ TF-IDF feature engineering
- ✅ Logistic Regression model trained
- ✅ Model evaluation with all metrics
- ✅ Single and batch prediction
- ✅ Confusion matrix visualization
- ✅ Model saving/loading
- ✅ Prediction probabilities
- ✅ CLI menu system
- ✅ CSV export functionality
- ✅ Comprehensive README documentation
- ✅ All code tested and working

---

## 💡 Next Steps (Optional Improvements)

1. **Expand Dataset**: Add 500+ samples for better accuracy
2. **Try Other Models**: SVM, Naive Bayes, Deep Learning
3. **Add GUI**: Create web interface with Flask/Streamlit
4. **API Endpoint**: Deploy as REST API
5. **Real-time Analysis**: Connect to social media feeds

---

## 📞 Support

All files are in: `D:\Internship Work\Multi Class Sentiment Analysis System\Sentiment_Classifier\`

For questions, refer to the comprehensive `README.md` file.

---

**Status:** ✅ TASK 1 COMPLETED SUCCESSFULLY  
**Date:** April 7, 2026  
**Organization:** Hasnain Karimain Educational Academy
