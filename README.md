# Credit Card Fraud Detection System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-red)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/ML%20Framework-scikit--learn-orange)](https://scikit-learn.org/)

A machine learning application that detects credit card fraud using Logistic Regression. The project includes both a trained model and an interactive web-based interface built with Streamlit.

## 🎯 Overview

This project implements a credit card fraud detection system that analyzes transaction characteristics to classify transactions as legitimate or fraudulent. The system uses a pre-trained Logistic Regression model trained on a credit card transaction dataset.

## 📊 Features

- **Real-time Fraud Detection**: Classify transactions instantly using the trained ML model
- **Interactive Web Interface**: User-friendly Streamlit application for predictions
- **Multiple Input Methods**:
  - Manual feature input
  - Sample data predictions
  - Batch prediction support
- **Feature Analysis**: 30 normalized transaction features plus temporal and amount data
- **Confidence Scores**: Get model certainty for each prediction

## 🛠️ Technical Stack

- **Machine Learning**: Scikit-learn (Logistic Regression)
- **Data Processing**: Pandas, NumPy
- **Interface**: Streamlit
- **Model Serialization**: Joblib
- **Visualization**: Matplotlib, Seaborn
- **Python**: 3.11+

## 📦 Installation

1. Clone the repository:
```bash
cd fraud_detection_project
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

Or use the project's pyproject.toml:
```bash
pip install -e .
```

## 🚀 Usage

### Train the Model

Before running the application for the first time, train the model:

```bash
python train.py
```

This will:
- Load the credit card dataset
- Split data into train/test sets
- Train the Logistic Regression model
- Generate evaluation metrics and plots
- Save the model to `model/fraud_model.pkl`

The training script will display:
- Classification reports with precision/recall/F1 scores
- ROC-AUC score and confusion matrix
- Performance visualization plots saved to `results/`

### Run the Web Application

Launch the Streamlit app:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Application Features

**Manual Input Tab**: Enter individual transaction features (V1-V28, Time, Amount) to get fraud predictions

**Sample Data Tab**: Test the model with pre-configured sample transactions

**Batch Predictions Tab**: Process multiple transactions at once

## 📁 Project Structure

```
fraud_detection_project/
├── app.py                 # Streamlit web application
├── train.py               # Model training script with evaluation
├── data/
│   └── creditcard.csv     # Training dataset
├── model/
│   └── fraud_model.pkl    # Trained Logistic Regression model
├── results/
│   └── model_evaluation.png  # Training evaluation plots
├── notebooks/
│   └── exploration.ipynb  # Data exploration and analysis
├── requirements.txt       # Project dependencies
├── pyproject.toml         # Project configuration
└── README.md              # This file
```

## 📈 Model Information

**Algorithm**: Logistic Regression

**Features** (30 total):
- **V1-V28**: Normalized PCA-transformed transaction features
- **Time**: Seconds elapsed since the first transaction
- **Amount**: Transaction amount in dollars

**Training Data**: Credit card transaction dataset with fraud labels

## 💡 Quick Start Example

1. Train the model: `python train.py`
2. Launch the Streamlit app: `streamlit run app.py`
3. Navigate to the "Sample Data" tab
4. Click a sample transaction to see the model's prediction
5. Check the confidence score for model certainty
6. Switch to "Manual Input" to test your own transaction data

## 🔍 Feature Categories

The model analyzes transaction characteristics across three categories:

- **Normalized Features (V1-V28)**: PCA-transformed features representing transaction characteristics
- **Temporal Information**: Time of transaction relative to first transaction
- **Amount Information**: Transaction amount in dollars

## ⚙️ Configuration

The Streamlit app is configured with:
- Page title: "Fraud Detection"
- Layout: Wide
- Icon: 💳
- Sidebar: Expanded by default

## 📚 Data Requirements

When making predictions, ensure:
- All 30 V-features are normalized/scaled values
- Time is in seconds (elapsed since first transaction)
- Amount is in dollars
- All inputs are numeric

## 🎓 Notebook

See `notebooks/exploration.ipynb` for:
- Data exploration and analysis
- Feature analysis
- Model performance metrics

## 📦 Dependencies

- numpy >= 2.4.2
- pandas >= 2.3.3
- scikit-learn >= 1.8.0
- matplotlib >= 3.10.8
- seaborn >= 0.13.2
- streamlit >= 1.54.0
- joblib >= 1.5.3

## 🤝 Contributing

Feel free to improve the model, add new features, or enhance the interface.

## 📝 License

This project is part of the Antigravity fraud detection initiative.

---

**Last Updated**: February 18, 2026 | **Version**: 1.1
