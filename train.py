"""
Credit Card Fraud Detection Model Training Script

This script loads the credit card dataset, trains a Logistic Regression model,
and saves it for use in the Streamlit application.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)


def load_data(filepath: str) -> pd.DataFrame:
    """Load credit card fraud dataset."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Fraud cases: {(df['Class'] == 1).sum()} ({(df['Class'] == 1).sum() / len(df) * 100:.2f}%)")
    return df


def prepare_data(df: pd.DataFrame) -> tuple:
    """Prepare features and target, handle missing values."""
    print("\nPreparing data...")
    
    # Handle missing values if any
    df = df.dropna()
    
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    return X, y


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """Scale features using StandardScaler."""
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train Logistic Regression model."""
    print("\nTraining Logistic Regression model...")
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced',  # Handle class imbalance
        solver='lbfgs'
    )
    
    model.fit(X_train, y_train)
    print("Model training completed!")
    
    return model


def evaluate_model(model: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate model performance."""
    print("\nEvaluating model...")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    # ROC-AUC Score
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {auc_score:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Store metrics
    metrics = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'auc_score': auc_score,
        'confusion_matrix': cm
    }
    
    return metrics


def plot_results(model: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray, 
                 metrics: dict) -> None:
    """Generate and save evaluation plots."""
    print("\nGenerating plots...")
    
    y_pred_proba = metrics['y_pred_proba']
    cm = metrics['confusion_matrix']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Evaluation', fontsize=16, fontweight='bold')
    
    # 1. Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'])
    axes[0, 0].set_title('Confusion Matrix')
    axes[0, 0].set_ylabel('Actual')
    axes[0, 0].set_xlabel('Predicted')
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = metrics['auc_score']
    axes[0, 1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})', linewidth=2)
    axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    axes[1, 0].plot(recall, precision, linewidth=2, label='Precision-Recall Curve')
    axes[1, 0].set_title('Precision-Recall Curve')
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # 4. Prediction Distribution
    axes[1, 1].hist(y_pred_proba[y_test == 0], bins=30, alpha=0.6, label='Legitimate', color='green')
    axes[1, 1].hist(y_pred_proba[y_test == 1], bins=30, alpha=0.6, label='Fraud', color='red')
    axes[1, 1].set_title('Prediction Probability Distribution')
    axes[1, 1].set_xlabel('Fraud Probability')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/model_evaluation.png', dpi=300, bbox_inches='tight')
    print("Plot saved to results/model_evaluation.png")
    plt.close()


def save_model(model: LogisticRegression, model_path: str = "model/fraud_model.pkl") -> None:
    """Save trained model to disk."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")


def main():
    """Main training pipeline."""
    print("="*50)
    print("CREDIT CARD FRAUD DETECTION MODEL TRAINING")
    print("="*50)
    
    try:
        # Load data
        df = load_data('data/creditcard.csv')
        
        # Prepare data
        X, y = prepare_data(df)
        
        # Split data
        print("\nSplitting data into train/test sets (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Training set: {X_train.shape}")
        print(f"Testing set: {X_test.shape}")
        
        # Scale features
        X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
        
        # Train model
        model = train_model(X_train_scaled, y_train)
        
        # Evaluate model
        metrics = evaluate_model(model, X_test_scaled, y_test)
        
        # Plot results
        plot_results(model, X_test_scaled, y_test, metrics)
        
        # Save model
        save_model(model)
        
        print("\n" + "="*50)
        print("Training completed successfully!")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        raise


if __name__ == "__main__":
    main()
