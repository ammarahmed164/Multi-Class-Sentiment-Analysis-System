"""
Multi-Class Sentiment Analysis System
Main module for model training, evaluation, and prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

from utils import (
    TextPreprocessor, plot_class_distribution, plot_confusion_matrix,
    print_evaluation_metrics, save_model, load_model, export_predictions_to_csv
)


class SentimentClassifier:
    """Multi-class sentiment classification system"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self.model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        )
        self.classes = ['Positive', 'Negative', 'Neutral', 'Mixed']
        self.is_trained = False
    
    def load_dataset(self, filepath):
        """Load and validate dataset"""
        print("\n" + "="*60)
        print("LOADING DATASET")
        print("="*60)
        
        df = pd.read_csv(filepath)
        print(f"✓ Dataset loaded: {len(df)} samples")
        print(f"✓ Columns: {list(df.columns)}")
        print(f"\nClass Distribution:")
        print(df['sentiment'].value_counts())
        
        # Validate classes
        unique_labels = set(df['sentiment'].unique())
        expected_labels = set(self.classes)
        if not unique_labels.issubset(expected_labels):
            raise ValueError(f"Unexpected labels found: {unique_labels - expected_labels}")
        
        return df
    
    def preprocess_data(self, df):
        """Preprocess text data"""
        print("\n" + "="*60)
        print("PREPROCESSING DATA")
        print("="*60)
        
        df = self.preprocessor.preprocess_dataframe(df, text_column='text')
        print("✓ Text preprocessing completed")
        print("  - Converted to lowercase")
        print("  - Removed punctuation and special characters")
        print("  - Removed stopwords")
        print("  - Tokenized and lemmatized")
        
        return df
    
    def extract_features(self, texts):
        """Convert text to numerical features using TF-IDF"""
        print("\n" + "="*60)
        print("FEATURE EXTRACTION (TF-IDF)")
        print("="*60)
        
        features = self.vectorizer.fit_transform(texts)
        print(f"✓ TF-IDF features created: {features.shape[1]} features")
        print(f"✓ Feature matrix shape: {features.shape}")
        
        return features
    
    def train_model(self, df, test_size=0.2, random_state=42):
        """Train the sentiment classification model"""
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Split data
        X_texts = df['cleaned_text']
        y_labels = df['sentiment']
        
        X_train_texts, X_test_texts, y_train, y_test = train_test_split(
            X_texts, y_labels, test_size=test_size, random_state=random_state,
            stratify=y_labels
        )
        
        print(f"✓ Training set: {len(X_train_texts)} samples")
        print(f"✓ Testing set: {len(X_test_texts)} samples")
        
        # Extract features
        X_train = self.extract_features(X_train_texts)
        X_test = self.vectorizer.transform(X_test_texts)
        
        # Train model
        print("\nTraining Logistic Regression model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test)
        
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Print detailed metrics
        print_evaluation_metrics(y_test, y_pred, self.classes)
        
        # Plot confusion matrix
        plot_confusion_matrix(
            y_test, y_pred, self.classes,
            save_path='confusion_matrix.png',
            show_plot=False
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'y_test': y_test,
            'y_pred': y_pred,
            'X_test_texts': X_test_texts
        }
    
    def predict_single(self, text):
        """Predict sentiment for a single text"""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")
        
        # Preprocess
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Vectorize
        features = self.vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        return prediction, probabilities
    
    def predict_batch(self, texts):
        """Predict sentiment for multiple texts"""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")
        
        # Preprocess
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # Vectorize
        features = self.vectorizer.transform(cleaned_texts)
        
        # Predict
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features)
        
        return predictions, probabilities
    
    def save_model(self, filepath='model.pkl'):
        """Save trained model"""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before saving")
        
        save_model(self.model, self.vectorizer, filepath)
    
    def interactive_mode(self):
        """Interactive prediction mode with user input"""
        print("\n" + "="*60)
        print("INTERACTIVE PREDICTION MODE")
        print("="*60)
        print("Enter text to analyze (or 'quit' to exit)")
        print("-" * 60)
        
        while True:
            user_input = input("\nEnter your sentence: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nExiting interactive mode...")
                break
            
            if not user_input:
                print("⚠ Please enter some text")
                continue
            
            try:
                prediction, probabilities = self.predict_single(user_input)
                
                print(f"\n{'='*60}")
                print(f"Predicted Sentiment: {prediction}")
                print(f"{'='*60}")
                
                # Show probabilities
                print("\nPrediction Probabilities:")
                for i, class_name in enumerate(self.classes):
                    prob = probabilities[i]
                    bar = '█' * int(prob * 30)
                    print(f"  {class_name:10s}: {prob:.4f} {bar}")
                
            except Exception as e:
                print(f"❌ Error: {e}")


def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("MULTI-CLASS SENTIMENT ANALYSIS SYSTEM")
    print("="*60)
    print("Hasnain Karimain Educational Academy")
    print("Software House & Training Center")
    print("="*60)
    
    # Initialize classifier
    classifier = SentimentClassifier()
    
    # Load dataset
    df = classifier.load_dataset('dataset.csv')
    
    # Plot class distribution
    plot_class_distribution(df['sentiment'], save_path='class_distribution.png', show_plot=False)
    
    # Preprocess data
    df = classifier.preprocess_data(df)
    
    # Train and evaluate model
    metrics = classifier.train_model(df, test_size=0.2)
    
    # Save model
    classifier.save_model('model.pkl')
    
    # Demo predictions
    print("\n" + "="*60)
    print("DEMO PREDICTIONS")
    print("="*60)
    
    demo_texts = [
        "I like the features but the app is very slow",
        "This product is absolutely amazing!",
        "It's okay, nothing special really",
        "Terrible experience, worst purchase ever"
    ]
    
    for text in demo_texts:
        prediction, probabilities = classifier.predict_single(text)
        print(f"\nInput: \"{text}\"")
        print(f"Predicted Sentiment: {prediction}")
    
    # Batch prediction demo
    print("\n" + "="*60)
    print("BATCH PREDICTION DEMO")
    print("="*60)
    
    predictions, probabilities = classifier.predict_batch(demo_texts)
    
    # Export batch predictions to CSV
    export_predictions_to_csv(
        demo_texts, predictions, probabilities,
        classifier.classes, 'demo_predictions.csv'
    )
    
    # Interactive mode
    classifier.interactive_mode()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"✓ Model saved: model.pkl")
    print(f"✓ Visualizations saved:")
    print(f"  - class_distribution.png")
    print(f"  - confusion_matrix.png")
    print(f"✓ Demo predictions exported: demo_predictions.csv")
    print("="*60)


if __name__ == "__main__":
    main()
