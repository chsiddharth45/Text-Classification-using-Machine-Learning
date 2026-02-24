import pandas as pd
import numpy as np
import re
import pickle
import warnings
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, classification_report, hamming_loss, jaccard_score, multilabel_confusion_matrix)
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings('ignore')

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

DATASET_PATH = "train.csv"
TEXT_COLUMN = "comment_text"
LABEL_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 5000
SAMPLE_SIZE = 20000
LOAD_SAVED_MODELS = True
MODEL_DIR = "."

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    return ' '.join(tokens)


def load_and_preprocess_data(dataset_path, text_column, label_columns, sample_size=None):
    print("=" * 60)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 60)
    
    print(f"\nLoading dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path)
    print(f"Original dataset shape: {df.shape}")
    
    print(f"\nColumns in dataset: {list(df.columns)}")
    print(f"\nUsing text column: '{text_column}'")
    print(f"Using label columns: {label_columns}")
    
    if sample_size and sample_size < len(df):
        print(f"\nSampling {sample_size} records from dataset...")
        df = df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
    
    print(f"\nClass distribution for each label:")
    for label in label_columns:
        print(f"  {label}: {df[label].sum()} positive samples")
    
    print("\nPreprocessing text data...")
    df['processed_text'] = df[text_column].apply(preprocess_text)
    
    df = df[df['processed_text'].str.len() > 0].reset_index(drop=True)
    print(f"Dataset shape after preprocessing: {df.shape}")
    
    return df


def get_models_and_params():
    models = {
        'KNN': {
            'model': OneVsRestClassifier(KNeighborsClassifier()),
            'params': {
                'estimator__n_neighbors': [3, 5, 7],
                'estimator__weights': ['uniform', 'distance']
            }
        },
        'SVM': {
            'model': OneVsRestClassifier(SVC(random_state=RANDOM_STATE)),
            'params': {
                'estimator__C': [0.1, 1, 10],
                'estimator__kernel': ['linear', 'rbf']
            }
        },
        'Logistic Regression': {
            'model': OneVsRestClassifier(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
            'params': {
                'estimator__C': [0.1, 1, 10],
                'estimator__solver': ['lbfgs', 'liblinear']
            }
        },
        'Decision Tree': {
            'model': OneVsRestClassifier(DecisionTreeClassifier(random_state=RANDOM_STATE)),
            'params': {
                'estimator__max_depth': [5, 10, 15, None],
                'estimator__min_samples_split': [2, 5, 10]
            }
        },
        'Naive Bayes': {
            'model': OneVsRestClassifier(MultinomialNB()),
            'params': {
                'estimator__alpha': [0.1, 0.5, 1.0]
            }
        }
    }
    return models


def train_and_evaluate_models(X_train, X_test, y_train, y_test, models_config, label_columns):
    results = {}
    best_models = {}
    all_predictions = {}
    
    print("\n" + "=" * 60)
    print("TRAINING AND EVALUATING MODELS (MULTI-LABEL)")
    print("=" * 60)
    
    for name, config in models_config.items():
        print(f"\n{'─' * 60}")
        print(f"Training: {name}")
        print('─' * 60)
        
        print(f"Performing hyperparameter tuning...")
        grid_search = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=3,
            scoring='f1_micro',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_models[name] = best_model
        
        print(f"Best parameters: {best_params}")
        
        y_pred = best_model.predict(X_test)
        all_predictions[name] = y_pred
        
        hamming = hamming_loss(y_test, y_pred)
        jaccard = jaccard_score(y_test, y_pred, average='samples', zero_division=0)
        precision_micro = precision_score(y_test, y_pred, average='micro', zero_division=0)
        recall_micro = recall_score(y_test, y_pred, average='micro', zero_division=0)
        f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        results[name] = {
            'Hamming Loss': hamming,
            'Jaccard Score': jaccard,
            'Precision (Micro)': precision_micro,
            'Recall (Micro)': recall_micro,
            'F1 (Micro)': f1_micro,
            'F1 (Macro)': f1_macro,
            'Best Params': best_params
        }
        
        print(f"\nEvaluation Metrics for {name}:")
        print(f"  Hamming Loss:     {hamming:.4f}")
        print(f"  Jaccard Score:    {jaccard:.4f}")
        print(f"  Precision (Micro): {precision_micro:.4f}")
        print(f"  Recall (Micro):    {recall_micro:.4f}")
        print(f"  F1 (Micro):        {f1_micro:.4f}")
        print(f"  F1 (Macro):        {f1_macro:.4f}")
        
        print(f"\nPer-Label Classification Report:")
        print(classification_report(y_test, y_pred, target_names=label_columns, zero_division=0))
        
        print(f"\nConfusion Matrix for each label:")
        mcm = multilabel_confusion_matrix(y_test, y_pred)
        for i, label in enumerate(label_columns):
            print(f"\n  {label}:")
            print(f"    TN: {mcm[i][0][0]:5d}  FP: {mcm[i][0][1]:5d}")
            print(f"    FN: {mcm[i][1][0]:5d}  TP: {mcm[i][1][1]:5d}")
    
    return results, best_models, all_predictions, y_test


def print_comparison_table(results):
    print("\n" + "=" * 60)
    print("MODEL COMPARISON TABLE (MULTI-LABEL)")
    print("=" * 60 + "\n")
    
    table_data = []
    for model_name, metrics in results.items():
        table_data.append([
            model_name,
            f"{metrics['Hamming Loss']:.4f}",
            f"{metrics['Jaccard Score']:.4f}",
            f"{metrics['Precision (Micro)']:.4f}",
            f"{metrics['Recall (Micro)']:.4f}",
            f"{metrics['F1 (Micro)']:.4f}",
            f"{metrics['F1 (Macro)']:.4f}"
        ])
    
    table_data.sort(key=lambda x: float(x[5]), reverse=True)
    
    headers = ['Model', 'Hamming Loss', 'Jaccard', 'Precision', 'Recall', 'F1 (Micro)', 'F1 (Macro)']
    print(tabulate(table_data, headers=headers, tablefmt='grid'))
    
    best_model_name = table_data[0][0]
    best_f1 = table_data[0][5]
    print(f"\nBest Overall Model: {best_model_name} (F1 Micro: {best_f1})")
    
    return best_model_name


def plot_model_comparison(results):
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    models = list(results.keys())
    metrics_to_plot = ['Precision (Micro)', 'Recall (Micro)', 'F1 (Micro)', 'F1 (Macro)']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        values = [results[model][metric] for model in models]
        bars = ax.bar(models, values, color=colors, edgecolor='black', linewidth=1.2)
        ax.set_title(metric, fontsize=12, fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1)
        ax.set_xticklabels(models, rotation=45, ha='right')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                   f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: model_comparison.png")
    plt.show()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    width = 0.15
    
    metrics_all = ['Hamming Loss', 'Jaccard Score', 'Precision (Micro)', 'Recall (Micro)', 'F1 (Micro)', 'F1 (Macro)']
    colors_all = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6', '#f39c12', '#1abc9c']
    
    for i, metric in enumerate(metrics_all):
        values = [results[model][metric] for model in models]
        ax.bar(x + i * width, values, width, label=metric, color=colors_all[i])
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('All Metrics Comparison Across Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(models)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig('all_metrics_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: all_metrics_comparison.png")
    plt.show()


def plot_confusion_matrices(y_test, all_predictions, label_columns, model_name='Logistic Regression'):
    if model_name not in all_predictions:
        model_name = list(all_predictions.keys())[0]
    
    y_pred = all_predictions[model_name]
    mcm = multilabel_confusion_matrix(y_test, y_pred)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Confusion Matrices - {model_name}', fontsize=16, fontweight='bold')
    
    for i, (label, ax) in enumerate(zip(label_columns, axes.flat)):
        cm = mcm[i]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Predicted 0', 'Predicted 1'],
                   yticklabels=['Actual 0', 'Actual 1'],
                   annot_kws={'size': 14})
        ax.set_title(f'{label}', fontsize=12, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('')
    
    plt.tight_layout()
    plt.savefig(f'confusion_matrices_{model_name.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"Saved: confusion_matrices_{model_name.lower().replace(' ', '_')}.png")
    plt.show()


def plot_label_distribution(df, label_columns):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    counts = [df[label].sum() for label in label_columns]
    colors = ['#e74c3c', '#c0392b', '#9b59b6', '#8e44ad', '#3498db', '#2980b9']
    
    ax1 = axes[0]
    bars = ax1.bar(label_columns, counts, color=colors, edgecolor='black')
    ax1.set_title('Distribution of Toxic Labels', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Label')
    ax1.set_ylabel('Count')
    ax1.set_xticklabels(label_columns, rotation=45, ha='right')
    for bar, count in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax2 = axes[1]
    ax2.pie(counts, labels=label_columns, autopct='%1.1f%%', colors=colors,
           explode=[0.05]*len(label_columns), shadow=True)
    ax2.set_title('Proportion of Toxic Labels', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('label_distribution.png', dpi=150, bbox_inches='tight')
    print("Saved: label_distribution.png")
    plt.show()


def plot_f1_scores_per_label(y_test, all_predictions, label_columns):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(label_columns))
    width = 0.15
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']
    
    for i, (model_name, y_pred) in enumerate(all_predictions.items()):
        f1_per_label = []
        for j in range(len(label_columns)):
            f1 = f1_score(y_test[:, j], y_pred[:, j], zero_division=0)
            f1_per_label.append(f1)
        ax.bar(x + i * width, f1_per_label, width, label=model_name, color=colors[i])
    
    ax.set_xlabel('Labels')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score Per Label Across Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(label_columns, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('f1_per_label.png', dpi=150, bbox_inches='tight')
    print("Saved: f1_per_label.png")
    plt.show()


def save_models(best_models, vectorizer, model_dir="."):
    print("\n" + "=" * 60)
    print("SAVING MODELS")
    print("=" * 60)
    
    vectorizer_path = f"{model_dir}/tfidf_vectorizer.pkl"
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Saved vectorizer: {vectorizer_path}")
    
    for name, model in best_models.items():
        safe_name = name.lower().replace(' ', '_')
        model_path = f"{model_dir}/best_{safe_name}_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Saved {name}: {model_path}")


def load_models(model_dir="."):
    print("\n" + "=" * 60)
    print("LOADING SAVED MODELS")
    print("=" * 60)
    
    vectorizer_path = f"{model_dir}/tfidf_vectorizer.pkl"
    if not os.path.exists(vectorizer_path):
        return None, None
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    print(f"Loaded vectorizer: {vectorizer_path}")
    
    model_names = ['KNN', 'SVM', 'Logistic Regression', 'Decision Tree', 'Naive Bayes']
    best_models = {}
    
    for name in model_names:
        safe_name = name.lower().replace(' ', '_')
        model_path = f"{model_dir}/best_{safe_name}_model.pkl"
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                best_models[name] = pickle.load(f)
            print(f"Loaded {name}: {model_path}")
    
    if not best_models:
        return None, None
    
    return best_models, vectorizer


def predict_custom_text(text, vectorizer, best_models, label_columns):
    processed_text = preprocess_text(text)
    
    if not processed_text:
        print("Warning: Text is empty after preprocessing.")
        return
    
    text_vectorized = vectorizer.transform([processed_text])
    
    print(f"\nOriginal text: {text[:100]}..." if len(text) > 100 else f"\nOriginal text: {text}")
    print(f"Processed text: {processed_text[:100]}..." if len(processed_text) > 100 else f"Processed text: {processed_text}")
    
    predictions = {}
    for name, model in best_models.items():
        pred = model.predict(text_vectorized)[0]
        predictions[name] = pred
        
        predicted_labels = [label_columns[i] for i, val in enumerate(pred) if val == 1]
        
        print(f"\n{name}:")
        if predicted_labels:
            print(f"  Predicted labels: {', '.join(predicted_labels)}")
        else:
            print(f"  Predicted labels: None (Clean text)")
        print(f"  Raw prediction: {pred}")
    
    return predictions


def interactive_prediction(vectorizer, best_models, label_columns):
    print("\n" + "=" * 60)
    print("CUSTOM TEXT PREDICTION (MULTI-LABEL)")
    print("=" * 60)
    print(f"\nLabels: {', '.join(label_columns)}")
    print("\nEnter your text below to get predictions from all models.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            text = input("\nEnter text to classify (or 'quit' to exit): ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("\nExiting prediction mode. Goodbye!")
                break
            
            if not text:
                print("Please enter some text.")
                continue
            
            predict_custom_text(text, vectorizer, best_models, label_columns)
            
        except KeyboardInterrupt:
            print("\n\nExiting prediction mode. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    print("\n" + "=" * 60)
    print("MULTI-LABEL TEXT CLASSIFICATION")
    print("=" * 60)
    print(f"\nDataset: {DATASET_PATH}")
    print(f"Text Column: {TEXT_COLUMN}")
    print(f"Label Columns: {LABEL_COLUMNS}")
    print(f"Sample Size: {SAMPLE_SIZE if SAMPLE_SIZE else 'All data'}")
    
    best_models = None
    vectorizer = None
    
    if LOAD_SAVED_MODELS:
        best_models, vectorizer = load_models(MODEL_DIR)
        if best_models and vectorizer:
            print(f"\nSuccessfully loaded {len(best_models)} saved models.")
            print("Skipping training phase...")
    
    if not best_models or not vectorizer:
        print("\nNo saved models found. Training from scratch...")
        
        df = load_and_preprocess_data(DATASET_PATH, TEXT_COLUMN, LABEL_COLUMNS, SAMPLE_SIZE)
        
        plot_label_distribution(df, LABEL_COLUMNS)
        
        X = df['processed_text']
        y = df[LABEL_COLUMNS].values
        
        print(f"\nSplitting data (Test size: {TEST_SIZE * 100}%)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        print(f"\nVectorizing text using TF-IDF (max_features={MAX_FEATURES})...")
        vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))
        X_train_vectorized = vectorizer.fit_transform(X_train)
        X_test_vectorized = vectorizer.transform(X_test)
        print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
        print(f"Feature matrix shape: {X_train_vectorized.shape}")
        
        models_config = get_models_and_params()
        
        results, best_models, all_predictions, y_test = train_and_evaluate_models(
            X_train_vectorized, X_test_vectorized, y_train, y_test, models_config, LABEL_COLUMNS
        )
        
        best_model_name = print_comparison_table(results)
        
        plot_model_comparison(results)
        plot_confusion_matrices(y_test, all_predictions, LABEL_COLUMNS, best_model_name)
        plot_f1_scores_per_label(y_test, all_predictions, LABEL_COLUMNS)
        
        save_models(best_models, vectorizer, MODEL_DIR)
    
    interactive_prediction(vectorizer, best_models, LABEL_COLUMNS)


if __name__ == "__main__":
    main()
