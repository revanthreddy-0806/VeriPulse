# IOMP: Machine Learning Fake News Detection System

A complete machine learning project for detecting fake news, featuring training pipelines, batch prediction, and an interactive Streamlit application.

## Overview

IOMP (Identify Online Misinformation Project) provides an end-to-end machine learning system for detecting fake news articles. The system encompasses the full ML lifecycle: from data loading and preprocessing to model training with scikit-learn, batch inference via command-line, and interactive analysis through a Streamlit web interface. Trained models and vectorizers are persisted as pickle files for reuse.

## Key Features

- **Train ML Model**: `train_model.py` - Trains a Logistic Regression classifier using TF-IDF vectorization on labeled news datasets
- **Batch Prediction**: `batch_predict.py` - Generate fake news predictions for CSV datasets via command-line interface
- **Interactive Analysis**: `interactive_app.py` - Streamlit web application for real-time fake news detection with visualizations
- **Model Evaluation**: `test_model.py` - Comprehensive model evaluation with accuracy, classification report, and confusion matrix
- **Feedback System**: `feedback_utils.py` - Save misclassifications to CSV for continuous model improvement
- **Real Example Discovery**: `find_real_examples.py` - Identify and analyze real vs. fake news examples from datasets

## Tech Stack

### AI/ML
- **Python** - Core programming language
- **scikit-learn** - Machine learning framework (Logistic Regression, TF-IDF Vectorization, model evaluation metrics)
- **pandas** - Data manipulation and CSV processing
- **pickle** - Model and vectorizer persistence

### Frontend/Tools
- **Streamlit** - Interactive web application framework (`interactive_app.py`)
- **Matplotlib / Seaborn** - Visualization (used in interactive_app.py)
- **Altair** - Charting library (used in interactive_app.py)

### Development
- **Jupyter / ipython** - Interactive development (implied by script structure)

## Architecture / Folder Structure

```
IOMP/
├── README.md              # This file
├── train_model.py         # ML training pipeline with Logistic Regression + TF-IDF
├── batch_predict.py       # Command-line batch prediction tool
├── interactive_app.py     # Streamlit web application for real-time detection
├── test_model.py          # Model evaluation with metrics and visualizations
├── feedback_utils.py      # Utility functions for saving user feedback
├── find_real_examples.py  # Discover real examples from Fake.csv / True.csv datasets
├── model.pkl              # Trained model persistence (generated after training)
├── tfidf.pkl              # TF-IDF vectorizer persistence (generated after training)
├── Fake.csv               # Dataset of fake news articles
├── True.csv               # Dataset of real news articles
└── feedback.csv           # User feedback log (appended by feedback_utils.py)
```

## Local Setup & Run Instructions

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/revanthreddy-0806/IOMP.git
cd IOMP

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt  # If present, otherwise install deps below
```

### Install Required Packages

```bash
pip install pandas scikit-learn streamlit matplotlib seaborn altair
```

### Option 1: Train the Model

```bash
# Train the ML model using Logistic Regression with TF-IDF
python train_model.py
```

This will:
- Load Fake.csv and True.csv datasets
- Preprocess text data and generate TF-IDF features
- Train a Logistic Regression classifier
- Save model.pkl and tfidf.pkl for later use
- Output classification accuracy and report

### Option 2: Run Batch Predictions

```bash
# Generate predictions on a CSV file
python batch_predict.py --input data.csv --output predictions.csv
```

Arguments:
- `--input`: Path to input CSV file (must contain a 'text' column)
- `--output`: Path to output CSV file (will include original data + prediction column)

### Option 3: Launch Interactive Streamlit App

```bash
# Start the interactive fake news detection web interface
streamlit run interactive_app.py
```

The app will be available at `http://localhost:8501` where you can:
- Enter news text to classify
- View prediction confidence
- See historical feedback
- Analyze model performance

### Option 4: Test the Model

```bash
# Run model evaluation on test data
python test_model.py
```

Evaluates the trained model and prints:
- Accuracy score
- Classification report (precision, recall, f1-score)
- Confusion matrix

### Option 5: Save Feedback for Model Improvement

```python
# Import and use the feedback utility
from feedback_utils import save_feedback

save_feedback("Your news text here", 0 or 1)  # 0 = fake, 1 = real
```

This appends the text and label to `feedback.csv` for continuous model improvement.

## Notes

- Ensure Fake.csv and True.csv are present in the working directory
- Model files (model.pkl, tfidf.pkl) are generated after running train_model.py
- For production use, consider expanding the model with ensemble methods or deep learning
- The Streamlit app provides an intuitive interface for non-technical users to classify news