"""
Utility functions for text preprocessing, visualization, and model management.
"""

import re
import nltk
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import os

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)


class TextPreprocessor:
    """Handles text preprocessing tasks"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """
        Clean and preprocess text:
        - Convert to lowercase
        - Remove punctuation and special characters
        - Remove stopwords
        - Tokenize and lemmatize
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters
        text = re.sub(r'[^\w\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        cleaned_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words
        ]
        
        return ' '.join(cleaned_tokens)
    
    def preprocess_dataframe(self, df, text_column='text'):
        """Apply preprocessing to an entire dataframe"""
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        return df


def plot_class_distribution(labels, save_path=None, show_plot=True):
    """Plot and save class distribution visualization"""
    plt.figure(figsize=(10, 6))
    label_counts = labels.value_counts()
    
    colors = ['#2ecc71', '#e74c3c', '#95a5a6', '#f39c12']
    bars = plt.bar(label_counts.index, label_counts.values, color=colors, edgecolor='black')
    
    plt.xlabel('Sentiment Class', fontsize=12, fontweight='bold')
    plt.ylabel('Count', fontsize=12, fontweight='bold')
    plt.title('Class Distribution in Dataset', fontsize=14, fontweight='bold', pad=20)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Class distribution plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(y_true, y_pred, classes, save_path=None, show_plot=True):
    """Plot and save confusion matrix visualization"""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    
    plt.xlabel('Predicted', fontsize=12, fontweight='bold')
    plt.ylabel('Actual', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def print_evaluation_metrics(y_true, y_pred, classes):
    """Print detailed evaluation metrics"""
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    print("\nClassification Report:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=classes))
    print("="*60)


def save_model(model, vectorizer, filepath='model.pkl'):
    """Save trained model and vectorizer"""
    model_data = {
        'model': model,
        'vectorizer': vectorizer
    }
    joblib.dump(model_data, filepath)
    print(f"✓ Model saved successfully to: {filepath}")


def load_model(filepath='model.pkl'):
    """Load trained model and vectorizer"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model_data = joblib.load(filepath)
    print(f"✓ Model loaded successfully from: {filepath}")
    return model_data['model'], model_data['vectorizer']


def export_predictions_to_csv(texts, predictions, probabilities, classes, filepath='predictions.csv'):
    """Export predictions with probabilities to CSV"""
    results_df = pd.DataFrame({
        'Text': texts,
        'Predicted_Sentiment': predictions
    })
    
    # Add probability columns for each class
    for i, class_name in enumerate(classes):
        results_df[f'Probability_{class_name}'] = probabilities[:, i]
    
    results_df.to_csv(filepath, index=False)
    print(f"✓ Predictions exported to: {filepath}")
    return results_df
