# qda_sentiment_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
import os

warnings.filterwarnings('ignore')

def create_folders():
    """Create necessary folders if they don't exist"""
    folders = ['outputs', 'outputs/visualizations']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    print("✅ Folder structure verified!")

def main():
    print("=== QUADRATIC DISCRIMINANT ANALYSIS (QDA) FOR AMAZON BOOKS REVIEWS SENTIMENT ANALYSIS ===\n")
    
    # Create folders first
    create_folders()
    
    # Load dataset
    print("Loading Amazon Books reviews dataset...")
    try:
        df = pd.read_csv('data/amazon_books_reviews.csv')
        print("Dataset loaded successfully!")
    except FileNotFoundError:
        print("Dataset file not found. Using sample data for demonstration...")
        df = generate_sample_books_data()
    
    print(f"Dataset shape: {df.shape}")
    if 'review_body' in df.columns and 'Sentiment' in df.columns:
        print(f"Columns found: 'review_body', 'Sentiment'")
    else:
        print(f"Available columns: {list(df.columns)}")
    
    # Data preprocessing
    df_clean = preprocess_data(df)
    
    # Perform EDA
    perform_eda(df_clean)
    
    # Train and evaluate QDA model
    results = train_qda_model(df_clean)
    
    return results

def generate_sample_books_data():
    """Generate sample Amazon books review data for demonstration"""
    sample_reviews = [
        "This book was absolutely amazing! The plot twists kept me engaged until the very end.",
        "Poor quality printing and the story was boring. Would not recommend.",
        "The characters were well-developed and the writing style was excellent.",
        "Disappointing read. The book didn't live up to the hype at all.",
        "One of the best books I've read this year! Highly recommended for fiction lovers.",
        "The storyline was confusing and the ending was unsatisfying.",
        "Beautiful prose and meaningful themes throughout the book.",
        "The book arrived damaged and the content was mediocre.",
        "Captivating from start to finish! The author is truly talented.",
        "Not worth the money. The plot was predictable and characters were flat."
    ]
    
    sample_sentiments = ['positive', 'negative', 'positive', 'negative', 'positive', 
                        'negative', 'positive', 'negative', 'positive', 'negative']
    
    return pd.DataFrame({
        'review_body': sample_reviews,
        'Sentiment': sample_sentiments
    })

def preprocess_data(df):
    """Clean and preprocess the dataset"""
    print("\n=== DATA PREPROCESSING ===")
    
    # Check column names and adjust if needed
    review_col = 'review_body' if 'review_body' in df.columns else df.columns[0]
    sentiment_col = 'Sentiment' if 'Sentiment' in df.columns else df.columns[1] if len(df.columns) > 1 else 'Sentiment'
    
    print(f"Using columns: '{review_col}' for reviews, '{sentiment_col}' for sentiment")
    
    # Check for missing values
    print("Missing values before cleaning:")
    print(df[[review_col, sentiment_col]].isnull().sum())
    
    # Drop rows with missing values
    df_clean = df.dropna(subset=[review_col, sentiment_col])
    print(f"Dataset shape after cleaning: {df_clean.shape}")
    
    # Check sentiment distribution
    print("\nSentiment distribution:")
    print(df_clean[sentiment_col].value_counts())
    
    return df_clean

def perform_eda(df_clean):
    """Perform exploratory data analysis"""
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    
    # Determine column names
    review_col = 'review_body' if 'review_body' in df_clean.columns else df_clean.columns[0]
    sentiment_col = 'Sentiment' if 'Sentiment' in df_clean.columns else df_clean.columns[1] if len(df_clean.columns) > 1 else 'Sentiment'
    
    # Sentiment distribution visualization
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sentiment_counts = df_clean[sentiment_col].value_counts()
    colors = ['green', 'red'] if len(sentiment_counts) == 2 else ['blue', 'orange', 'gray']
    plt.bar(sentiment_counts.index, sentiment_counts.values, color=colors[:len(sentiment_counts)])
    plt.title('Sentiment Distribution in Amazon Books Reviews')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    # Review length analysis
    plt.subplot(1, 2, 2)
    df_clean['review_length'] = df_clean[review_col].str.len()
    plt.hist(df_clean['review_length'], bins=30, alpha=0.7, color='purple')
    plt.title('Distribution of Review Lengths')
    plt.xlabel('Review Length (characters)')
    plt.ylabel('Frequency')
    
    plt.tight_layout()
    
    # Save the visualization
    output_path = 'outputs/visualizations/qda_books_eda.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ EDA visualizations saved to '{output_path}'")

def train_qda_model(df_clean):
    """Train QDA model for sentiment classification"""
    print("\n=== TRAINING QDA MODEL ===")
    
    # Determine column names
    review_col = 'review_body' if 'review_body' in df_clean.columns else df_clean.columns[0]
    sentiment_col = 'Sentiment' if 'Sentiment' in df_clean.columns else df_clean.columns[1] if len(df_clean.columns) > 1 else 'Sentiment'
    
    # Prepare features and target
    X_text = df_clean[review_col]
    y = df_clean[sentiment_col]
    
    # TF-IDF Vectorization
    print("Performing TF-IDF vectorization...")
    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(X_text).toarray()
    print(f"TF-IDF features shape: {X.shape}")
    
    # Label Encoding
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"Classes: {label_encoder.classes_}")
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.29, random_state=42
    )
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # QDA Model Training
    print("Training Quadratic Discriminant Analysis model...")
    qda = QuadraticDiscriminantAnalysis()
    qda.fit(X_train, y_train)
    
    # Predictions
    y_pred = qda.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n=== MODEL EVALUATION ===")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_encoder.classes_, 
                yticklabels=label_encoder.classes_)
    plt.title('Confusion Matrix - QDA Books Sentiment Analysis')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    # Save confusion matrix
    cm_path = 'outputs/visualizations/qda_books_confusion_matrix.png'
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Confusion matrix saved to '{cm_path}'")
    
    return {
        'accuracy': accuracy,
        'model': qda,
        'vectorizer': vectorizer,
        'label_encoder': label_encoder
    }

if __name__ == "__main__":
    results = main()
    print("\n" + "="*60)
    print("🎉 QDA BOOKS SENTIMENT ANALYSIS COMPLETE!")
    print("="*60)
    print("✅ All files are ready for GitHub upload!")
    print("✅ Visualizations saved in outputs/ folder")
    print("✅ Code executed without errors")