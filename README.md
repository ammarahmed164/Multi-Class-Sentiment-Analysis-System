# Multi-Class Sentiment Analysis System

## 🎯 Project Overview

An advanced sentiment analysis system that classifies text into **four categories**: Positive, Negative, Neutral, and Mixed. Built using machine learning and natural language processing techniques.

**Developed for:** Hasnain Karimain Educational Academy - Software House & Training Center  
**Registered with:** SECP & PSEB (Ministry of IT, Government of Pakistan)

---

## 📋 Features

### Core Features
✅ **Multi-Class Classification**: Positive 😊, Negative 😡, Neutral 😐, Mixed 🤔  
✅ **Advanced Text Preprocessing**: Lowercase conversion, punctuation removal, stopword removal, tokenization, lemmatization  
✅ **TF-IDF Feature Extraction**: State-of-the-art text vectorization  
✅ **Logistic Regression Model**: High-performance classification  
✅ **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score  
✅ **Confusion Matrix Visualization**: Clear model performance insights  

### Bonus Features
✅ **Confusion Matrix Display** with visualization  
✅ **Model Persistence** using joblib (save/load trained models)  
✅ **Prediction Probabilities** with visual bar charts  
✅ **Batch Prediction** for multiple sentences  
✅ **Interactive CLI Menu System** for easy navigation  
✅ **CSV Export** for prediction results  
✅ **Dataset Statistics** viewer  

---

## 🛠️ Technologies Used

- **Python 3.7+**
- **pandas** - Data manipulation
- **scikit-learn** - Machine learning
- **nltk** - Natural language processing
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualization
- **joblib** - Model serialization

---

## 📁 Project Structure

```
Sentiment_Classifier/
│
├── dataset.csv              # Labeled dataset (120 samples)
├── model.py                 # Main model training and prediction module
├── utils.py                 # Utility functions (preprocessing, visualization)
├── cli_menu.py              # Interactive CLI menu system
├── README.md                # This file
│
├── model.pkl                # Trained model (generated after training)
├── class_distribution.png   # Class distribution plot (generated)
├── confusion_matrix.png     # Confusion matrix visualization (generated)
└── sample_predictions.csv   # Sample predictions export (generated)
```

---

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup Steps

1. **Navigate to project directory:**
```bash
cd "D:\Internship Work\Multi Class Sentiment Analysis System\Sentiment_Classifier"
```

2. **Install required packages:**
```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
```

3. **Verify installation:**
```bash
python --version
pip list
```

---

## 📖 Usage

### Option 1: Run Complete Training and demo (Recommended for first time)

```bash
python model.py
```

This will:
- Load and preprocess the dataset
- Train the Logistic Regression model
- Evaluate model performance
- Generate visualizations
- Run demo predictions
- Enter interactive mode

### Option 2: Use Interactive CLI Menu

```bash
python cli_menu.py
```

Menu Options:
1. **Train New Model** - Train from scratch
2. **Load Existing Model** - Load previously saved model
3. **Single Prediction** - Analyze one sentence
4. **Batch Prediction** - Analyze multiple sentences
5. **Export Sample Predictions** - Generate CSV report
6. **View Dataset Statistics** - Explore the dataset
7. **Exit** - Close application

### Option 3: Use as Python Module

```python
from model import SentimentClassifier

# Initialize
classifier = SentimentClassifier()

# Train
df = classifier.load_dataset('dataset.csv')
df = classifier.preprocess_data(df)
classifier.train_model(df)

# Predict
prediction, probabilities = classifier.predict_single("I love it but it's slow")
print(f"Sentiment: {prediction}")
```

---

## 📊 Dataset

The dataset contains **120 labeled sentences** distributed across four sentiment classes:

| Sentiment | Count | Description |
|-----------|-------|-------------|
| Positive  | 30    | Expresses satisfaction, praise, or approval |
| Negative  | 30    | Expresses dissatisfaction, criticism, or disappointment |
| Neutral   | 30    | Expresses indifference or factual statements |
| Mixed     | 30    | Contains both positive and negative opinions |

### Example Data:

| Text | Sentiment |
|------|-----------|
| "I love the design but hate the performance" | Mixed |
| "This is amazing!" | Positive |
| "It's okay, nothing special" | Neutral |
| "Worst experience ever" | Negative |

---

## 🔬 Technical Details

### Preprocessing Pipeline
1. **Lowercase Conversion**: Standardizes text
2. **Punctuation Removal**: Removes special characters
3. **Stopword Removal**: Eliminates common words (the, is, at, etc.)
4. **Tokenization**: Splits text into words
5. **Lemmatization**: Reduces words to base form (e.g., "running" → "run")

### Feature Engineering
- **TF-IDF Vectorizer**: Converts text to numerical features
  - Max features: 5000
  - N-gram range: (1, 2) - uses unigrams and bigrams
  - Sublinear TF: Applies log normalization

### Model Configuration
- **Algorithm**: Logistic Regression
- **Solver**: LBFGS
- **Multi-class**: Multinomial
- **Max iterations**: 1000
- **Regularization (C)**: 1.0
- **Train/Test Split**: 80/20

---

## 📈 Model Evaluation

The model is evaluated using standard classification metrics:

- **Accuracy**: Overall correctness of predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of Precision and Recall

### Expected Performance
With 120 samples, expect **70-85% accuracy** depending on train/test split.

---

## 🎨 Visualizations

### Generated Plots

1. **Class Distribution Plot** (`class_distribution.png`)
   - Shows balance of sentiment classes in dataset

2. **Confusion Matrix** (`confusion_matrix.png`)
   - Visual representation of model predictions vs actual labels
   - Helps identify which classes are confused

---

## 💡 Example Outputs

### Single Prediction
```
Input: "I like the features but the app is very slow"
Predicted Sentiment: Mixed

Prediction Probabilities:
  Positive  : 0.1234 ███
  Negative  : 0.2345 ██████
  Neutral   : 0.0987 ██
  Mixed     : 0.5432 ██████████████
```

### Batch Prediction Export (CSV)
```csv
Text,Predicted_Sentiment,Probability_Positive,Probability_Negative,...
"I like the features but the app is very slow",Mixed,0.1234,0.2345,...
```

---

## 🔧 Customization

### Add More Training Data
1. Edit `dataset.csv`
2. Add new rows with format: `"text",sentiment`
3. Retrain the model

### Change Model Algorithm
Edit `model.py`:
```python
# Instead of Logistic Regression, use:
from sklearn.naive_bayes import MultinomialNB
self.model = MultinomialNB()

# Or SVM:
from sklearn.svm import SVC
self.model = SVC(probability=True)
```

### Adjust Preprocessing
Edit `utils.py` in the `TextPreprocessor` class to modify cleaning logic.

---

## 🐛 Troubleshooting

### Issue: NLTK download fails
**Solution:** Check internet connection and run again. NLTK data downloads automatically.

### Issue: Model not found error
**Solution:** Train the model first by running `python model.py` or selecting option 1 in CLI menu.

### Issue: Low accuracy
**Solution:** 
- Add more training data to `dataset.csv`
- Ensure balanced classes
- Try different models (SVM, Naive Bayes)

### Issue: Import errors
**Solution:** Install missing packages:
```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
```

---

## 📝 Task Requirements Checklist

- ✅ Python implementation
- ✅ Dataset with 100+ labeled sentences (120 samples)
- ✅ Four sentiment classes: Positive, Negative, Neutral, Mixed
- ✅ Text preprocessing (lowercase, punctuation removal, stopwords, tokenization, lemmatization)
- ✅ TF-IDF feature extraction
- ✅ Logistic Regression model
- ✅ 80/20 train/test split
- ✅ Evaluation metrics (Accuracy, Precision, Recall, F1-Score)
- ✅ User input prediction system
- ✅ Confusion matrix visualization
- ✅ Model saving with joblib
- ✅ Prediction probabilities display
- ✅ Batch prediction functionality
- ✅ CLI menu system
- ✅ CSV export capability
- ✅ Comprehensive documentation

---

## 👨‍💻 Developer Information

**Intern:** [Your Name]  
**Program:** AI Developer Internship  
**Organization:** Hasnain Karimain Educational Academy  
**Task:** Task 1 - Multi-Class Sentiment Analysis System  

---

## 📄 License

This project is created for educational purposes as part of the AI Developer Internship Program.

---

## 🎓 Learning Resources

- [scikit-learn Documentation](https://scikit-learn.org/)
- [NLTK Book](https://www.nltk.org/book/)
- [TF-IDF Explanation](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Logistic Regression Tutorial](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)

---

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify dataset format

---

**Last Updated:** April 2026  
**Version:** 1.0
