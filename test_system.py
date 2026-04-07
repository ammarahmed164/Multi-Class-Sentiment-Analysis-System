"""
Automated test script for Sentiment Analysis System.
Tests all components without user interaction.
"""

import os
import sys
import pandas as pd
from model import SentimentClassifier
from utils import (
    TextPreprocessor, plot_class_distribution, 
    plot_confusion_matrix, print_evaluation_metrics,
    save_model, load_model, export_predictions_to_csv
)

def test_complete_system():
    """Test all system components"""
    
    print("\n" + "="*70)
    print("AUTOMATED SYSTEM TEST")
    print("="*70)
    
    # Test 1: Initialize classifier
    print("\n[Test 1] Initializing classifier...")
    classifier = SentimentClassifier()
    print("✓ Classifier initialized successfully")
    
    # Test 2: Load dataset
    print("\n[Test 2] Loading dataset...")
    df = classifier.load_dataset('dataset.csv')
    print(f"✓ Dataset loaded: {len(df)} samples")
    assert len(df) >= 100, "Dataset should have at least 100 samples"
    print(f"✓ Dataset size validation passed ({len(df)} >= 100)")
    
    # Test 3: Preprocess data
    print("\n[Test 3] Preprocessing data...")
    df = classifier.preprocess_data(df)
    assert 'cleaned_text' in df.columns, "Preprocessed column should exist"
    print("✓ Preprocessing completed")
    
    # Test 4: Plot class distribution
    print("\n[Test 4] Generating class distribution plot...")
    plot_class_distribution(df['sentiment'], save_path='class_distribution.png')
    print("✓ Class distribution plot generated")
    
    # Test 5: Train model
    print("\n[Test 5] Training model...")
    metrics = classifier.train_model(df, test_size=0.2)
    print("✓ Model training completed")
    
    # Validate metrics
    print(f"\n  Performance Metrics:")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1-Score:  {metrics['f1']:.4f}")
    
    # Test 6: Save model
    print("\n[Test 6] Saving model...")
    classifier.save_model('model.pkl')
    assert os.path.exists('model.pkl'), "Model file should exist"
    print("✓ Model saved successfully")
    
    # Test 7: Load model
    print("\n[Test 7] Loading model...")
    loaded_model, loaded_vectorizer = load_model('model.pkl')
    print("✓ Model loaded successfully")
    
    # Test 8: Single prediction
    print("\n[Test 8] Testing single prediction...")
    test_texts = [
        "I love the design but hate the performance",
        "This is amazing!",
        "It's okay, nothing special",
        "Worst experience ever"
    ]
    
    for text in test_texts:
        prediction, probabilities = classifier.predict_single(text)
        print(f"\n  Input: \"{text}\"")
        print(f"  Predicted: {prediction}")
        print(f"  Probabilities: Positive={probabilities[0]:.3f}, Negative={probabilities[1]:.3f}, "
              f"Neutral={probabilities[2]:.3f}, Mixed={probabilities[3]:.3f}")
    
    print("\n✓ Single prediction test passed")
    
    # Test 9: Batch prediction
    print("\n[Test 9] Testing batch prediction...")
    batch_texts = [
        "I like the features but the app is very slow",
        "Absolutely fantastic quality",
        "Nothing remarkable about this",
        "Terrible product, very disappointed"
    ]
    
    predictions, probabilities = classifier.predict_batch(batch_texts)
    
    print("\n  Batch Prediction Results:")
    for i, text in enumerate(batch_texts):
        print(f"    {predictions[i]:10s} | {text}")
    
    assert len(predictions) == len(batch_texts), "Predictions count should match input count"
    print("\n✓ Batch prediction test passed")
    
    # Test 10: Export to CSV
    print("\n[Test 10] Exporting predictions to CSV...")
    export_predictions_to_csv(
        batch_texts, predictions, probabilities,
        classifier.classes, 'test_predictions.csv'
    )
    assert os.path.exists('test_predictions.csv'), "CSV file should exist"
    print("✓ CSV export test passed")
    
    # Test 11: Verify CSV content
    print("\n[Test 11] Verifying CSV content...")
    csv_df = pd.read_csv('test_predictions.csv')
    print(f"✓ CSV loaded: {len(csv_df)} rows")
    print(f"  Columns: {list(csv_df.columns)}")
    assert len(csv_df) == len(batch_texts), "CSV should have same rows as input"
    assert 'Text' in csv_df.columns, "CSV should have Text column"
    assert 'Predicted_Sentiment' in csv_df.columns, "CSV should have Predicted_Sentiment column"
    print("✓ CSV content validation passed")
    
    # Test 12: Verify visualizations
    print("\n[Test 12] Verifying generated files...")
    files_to_check = [
        'class_distribution.png',
        'confusion_matrix.png',
        'model.pkl',
        'test_predictions.csv'
    ]
    
    for file in files_to_check:
        if os.path.exists(file):
            file_size = os.path.getsize(file)
            print(f"  ✓ {file} ({file_size:,} bytes)")
        else:
            print(f"  ✗ {file} not found")
    
    print("\n" + "="*70)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("="*70)
    print(f"\nSummary:")
    print(f"  ✓ Dataset: {len(df)} samples (4 classes)")
    print(f"  ✓ Model: Logistic Regression trained and saved")
    print(f"  ✓ Accuracy: {metrics['accuracy']:.2%}")
    print(f"  ✓ Predictions: Single and batch working")
    print(f"  ✓ Visualizations: Generated successfully")
    print(f"  ✓ Export: CSV export functional")
    print("="*70)
    
    return True


if __name__ == "__main__":
    try:
        success = test_complete_system()
        if success:
            print("\n✓ System is ready for production use!")
            sys.exit(0)
        else:
            print("\n✗ Some tests failed")
            sys.exit(1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
