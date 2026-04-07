"""
CLI Menu System for Multi-Class Sentiment Analysis
Provides interactive menu options for users.
"""

import os
import sys
import pandas as pd
from model import SentimentClassifier
from utils import load_model, export_predictions_to_csv


def display_menu():
    """Display main menu options"""
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS SYSTEM - MAIN MENU")
    print("="*60)
    print("1. Train New Model")
    print("2. Load Existing Model")
    print("3. Single Prediction")
    print("4. Batch Prediction (Multiple Sentences)")
    print("5. Export Sample Predictions to CSV")
    print("6. View Dataset Statistics")
    print("7. Exit")
    print("="*60)


def train_new_model():
    """Train a new model from scratch"""
    classifier = SentimentClassifier()
    
    if not os.path.exists('dataset.csv'):
        print("❌ Error: dataset.csv not found in current directory")
        return None
    
    df = classifier.load_dataset('dataset.csv')
    df = classifier.preprocess_data(df)
    metrics = classifier.train_model(df, test_size=0.2)
    classifier.save_model('model.pkl')
    
    print("\n✓ Model trained and saved successfully!")
    return classifier


def load_existing_model():
    """Load a previously trained model"""
    if not os.path.exists('model.pkl'):
        print("❌ Error: model.pkl not found. Please train a model first.")
        return None
    
    classifier = SentimentClassifier()
    model, vectorizer = load_model('model.pkl')
    classifier.model = model
    classifier.vectorizer = vectorizer
    classifier.is_trained = True
    
    print("✓ Model loaded successfully!")
    return classifier


def single_prediction(classifier):
    """Make prediction for a single sentence"""
    if classifier is None:
        print("❌ No model available. Please train or load a model first.")
        return
    
    print("\n" + "-"*60)
    user_input = input("Enter your sentence: ").strip()
    
    if not user_input:
        print("⚠ Empty input. Please enter some text.")
        return
    
    try:
        prediction, probabilities = classifier.predict_single(user_input)
        
        print(f"\n{'='*60}")
        print(f"Predicted Sentiment: {prediction}")
        print(f"{'='*60}")
        
        print("\nPrediction Probabilities:")
        for i, class_name in enumerate(classifier.classes):
            prob = probabilities[i]
            bar = '█' * int(prob * 30)
            print(f"  {class_name:10s}: {prob:.4f} {bar}")
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")


def batch_prediction(classifier):
    """Make predictions for multiple sentences"""
    if classifier is None:
        print("❌ No model available. Please train or load a model first.")
        return
    
    print("\n" + "-"*60)
    print("Enter multiple sentences (one per line).")
    print("Type 'done' when finished.")
    print("-" * 60)
    
    texts = []
    while True:
        text = input(f"Sentence {len(texts) + 1}: ").strip()
        if text.lower() == 'done':
            break
        if text:
            texts.append(text)
    
    if not texts:
        print("⚠ No sentences entered.")
        return
    
    try:
        predictions, probabilities = classifier.predict_batch(texts)
        
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        
        for i, text in enumerate(texts):
            print(f"\nInput: \"{text}\"")
            print(f"Predicted Sentiment: {predictions[i]}")
        
        # Ask if user wants to export to CSV
        export = input("\nExport to CSV? (yes/no): ").strip().lower()
        if export in ['yes', 'y']:
            filename = input("Enter filename (default: batch_predictions.csv): ").strip()
            if not filename:
                filename = 'batch_predictions.csv'
            elif not filename.endswith('.csv'):
                filename += '.csv'
            
            export_predictions_to_csv(
                texts, predictions, probabilities,
                classifier.classes, filename
            )
            print(f"✓ Results exported to: {filename}")
        
    except Exception as e:
        print(f"❌ Error during batch prediction: {e}")


def export_sample_predictions(classifier):
    """Export sample predictions to CSV"""
    if classifier is None:
        print("❌ No model available. Please train or load a model first.")
        return
    
    sample_texts = [
        "I like the features but the app is very slow",
        "This product is absolutely amazing and works perfectly",
        "It's okay, nothing special really",
        "Terrible experience, worst purchase ever made",
        "Good quality but shipping was delayed",
        "Exceeded my expectations, highly recommend to everyone",
        "Average product, does what it claims",
        "Broken on arrival, very disappointed with quality"
    ]
    
    try:
        predictions, probabilities = classifier.predict_batch(sample_texts)
        
        export_predictions_to_csv(
            sample_texts, predictions, probabilities,
            classifier.classes, 'sample_predictions.csv'
        )
        
        print("\nSample Predictions:")
        print("-" * 60)
        for i, text in enumerate(sample_texts):
            print(f"  {predictions[i]:10s} | {text}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def view_dataset_statistics():
    """Display dataset statistics"""
    if not os.path.exists('dataset.csv'):
        print("❌ Error: dataset.csv not found")
        return
    
    try:
        df = pd.read_csv('dataset.csv')
        
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"\nTotal Samples: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        
        print("\nClass Distribution:")
        print("-" * 60)
        class_counts = df['sentiment'].value_counts()
        for sentiment, count in class_counts.items():
            percentage = (count / len(df)) * 100
            bar = '█' * int(percentage / 2)
            print(f"  {sentiment:10s}: {count:3d} ({percentage:5.1f}%) {bar}")
        
        print("\nSample Data:")
        print("-" * 60)
        for idx, row in df.head(5).iterrows():
            print(f"  [{row['sentiment']:8s}] {row['text']}")
        
    except Exception as e:
        print(f"❌ Error reading dataset: {e}")


def main():
    """Main CLI application"""
    print("\n" + "="*60)
    print("MULTI-CLASS SENTIMENT ANALYSIS SYSTEM")
    print("="*60)
    print("Hasnain Karimain Educational Academy")
    print("Software House & Training Center")
    print("="*60)
    
    classifier = None
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (1-7): ").strip()
        
        if choice == '1':
            classifier = train_new_model()
        
        elif choice == '2':
            classifier = load_existing_model()
        
        elif choice == '3':
            single_prediction(classifier)
        
        elif choice == '4':
            batch_prediction(classifier)
        
        elif choice == '5':
            export_sample_predictions(classifier)
        
        elif choice == '6':
            view_dataset_statistics()
        
        elif choice == '7':
            print("\n" + "="*60)
            print("Thank you for using Sentiment Analysis System!")
            print("="*60)
            sys.exit(0)
        
        else:
            print("❌ Invalid choice. Please enter a number between 1 and 7.")
        
        # Pause before showing menu again
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()
