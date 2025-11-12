
"""
Improvements:
1. Added data standardization (StandardScaler)
2. Added confusion matrix visualization
3. Enhanced data loading robustness
4. Optimized evaluation report output
"""

# ============ Environment Check ============
import sys
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def check_environment():
    """Verify required libraries are installed"""
    required = {
        'imbalanced-learn': 'imblearn',
        'xgboost': 'xgboost',
        'scikit-learn': 'sklearn',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    missing = []
    for pkg, mod in required.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"\n[ERROR] Missing required libraries: {', '.join(missing)}")
        print("Please install using:")
        print(f"pip install {' '.join(missing)}")
        sys.exit(1)

# ============ Main Program ============
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, log_loss, confusion_matrix

class SafeSMOTE:
    """Safe Oversampler (automatically handles small samples)"""
    def __init__(self):
        self.sampler = None
    
    def fit_resample(self, X, y):
        class_counts = Counter(y)
        min_samples = min(class_counts.values())
        
        # Dynamic strategy: minority classes expanded up to 5x
        median_size = int(np.median(list(class_counts.values())))
        strategy = {
            cls: min(int(median_size * 1.2), count * 5)
            for cls, count in class_counts.items()
            if count < median_size
        }
        
        try:
            k = max(1, min(3, min_samples - 1))
            self.sampler = SMOTE(
                sampling_strategy=strategy,
                k_neighbors=k,
                random_state=42
            )
            return self.sampler.fit_resample(X, y)
        except Exception as e:
            print(f"[SMOTE Exception] Switching to RandomOverSampler: {str(e)}")
            from imblearn.over_sampling import RandomOverSampler
            return RandomOverSampler().fit_resample(X, y)

def load_data():
    """Load data and unify feature dimensions"""
    try:
        # Load data (check and remove irrelevant columns)
        X_train = pd.read_csv("C:/Users/Lenovo/Desktop/comp9417/X_train_sorted.csv")
        if "label" in X_train.columns:
            X_train = X_train.drop(columns=["label", "original_index"], errors="ignore")
        y_train = pd.read_csv("C:/Users/Lenovo/Desktop/comp9417/y_train.csv").values.flatten()
        
        X_test1 = pd.read_csv("C:/Users/Lenovo/Desktop/comp9417/X_test_1.csv")
        if "label" in X_test1.columns:
            X_test1 = X_test1.drop(columns=["label", "original_index"], errors="ignore")
        
        X_test2 = pd.read_csv("C:/Users/Lenovo/Desktop/comp9417/X_test_2.csv")
        if "label" in X_test2.columns:
            X_test2 = X_test2.drop(columns=["label", "original_index"], errors="ignore")
        
        y_test2 = pd.read_csv("C:/Users/Lenovo/Desktop/comp9417/y_test_2_reduced.csv").values.flatten()

        # Convert to numpy arrays
        X_train = X_train.values
        X_test1 = X_test1.values
        X_test2 = X_test2.values

        # Unify feature dimensions
        min_features = min(X_train.shape[1], X_test1.shape[1], X_test2.shape[1])
        X_train = X_train[:, :min_features]
        X_test1 = X_test1[:, :min_features]
        X_test2 = X_test2[:, :min_features]
        
        # Data standardization
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test1 = scaler.transform(X_test1)
        X_test2 = scaler.transform(X_test2)
        
        print("\n=== Data Statistics ===")
        print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Test1: {X_test1.shape[0]} unlabeled samples")
        print(f"Test2: First 202 labeled, last {len(X_test2)-202} unlabeled")
        print("Class distribution:", sorted(Counter(y_train).items()))
        
        return X_train, y_train, X_test1, X_test2, y_test2, scaler
    except Exception as e:
        print(f"\n[Data Loading Failed] Error: {str(e)}")
        sys.exit(1)

def train_model(X_train, y_train, X_val, y_val):
    """Optimized XGBoost training"""
    # Calculate class weights (inverse frequency)
    class_weights = len(y_train) / (28 * np.bincount(y_train))
    
    model = XGBClassifier(
        objective='multi:softprob',
        num_class=28,
        eval_metric='mlogloss',
        n_estimators=100,
        max_depth=8,
        learning_rate=0.01,
        subsample=0.9,
        colsample_bytree=1.0,
        reg_alpha=0.5,
        reg_lambda=1.0,
        scale_pos_weight=class_weights,
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=20
    )
    return model

def plot_confusion_matrix(y_true, y_pred, classes, title):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{title.lower().replace(' ', '_')}.png")
    plt.close()

def evaluate_model(model, X_test, y_test, le, dataset_name):
    """Evaluate model and generate detailed report"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Decode labels
    y_test_decoded = le.inverse_transform(y_test)
    y_pred_decoded = le.inverse_transform(y_pred)
    
    # Generate classification report
    print(f"\n=== {dataset_name} Classification Report ===")
    report = classification_report(
        y_test_decoded, 
        y_pred_decoded,
        output_dict=True,
        zero_division=0
    )
    
    # Convert to DataFrame for better display
    report_df = pd.DataFrame(report).transpose()
    print(report_df.round(2))
    
    # Calculate weighted log loss
    weighted_loss = log_loss(y_test, y_proba, labels=np.arange(len(le.classes_)))
    print(f"\n[{dataset_name}] Weighted Log Loss: {weighted_loss:.4f}")

    # Plot confusion matrix
    plot_confusion_matrix(
        y_test_decoded, 
        y_pred_decoded,
        classes=le.classes_,
        title=f"Confusion Matrix - {dataset_name}"
    )

    # Print key metrics
    print("\n=== Key Metrics Summary ===")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro Avg Precision: {report['macro avg']['precision']:.4f}")
    print(f"Macro Avg Recall: {report['macro avg']['recall']:.4f}")
    print(f"Macro Avg F1-score: {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted Avg Precision: {report['weighted avg']['precision']:.4f}")
    print(f"Weighted Avg Recall: {report['weighted avg']['recall']:.4f}")
    print(f"Weighted Avg F1-score: {report['weighted avg']['f1-score']:.4f}")
    
    return report

def main():
    # Environment check
    check_environment()
    
    # 1. Load data
    X_train, y_train, X_test1, X_test2, y_test2, scaler = load_data()
    
    # 2. Label encoding
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test2_enc = le.transform(y_test2)  # Only encode first 202
    
    # 3. Merge augmented data (only labeled portion of Test2)
    X_train_ext = np.vstack([X_train, X_test2[:202]])
    y_train_ext = np.concatenate([y_train_enc, y_test2_enc])
    
    # 4. Cross-validation training
    print("\n=== Cross-Validation Training ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    cv_reports = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_ext, y_train_ext)):
        print(f"\nFold {fold + 1}")
        X_fold_train, X_val = X_train_ext[train_idx], X_train_ext[val_idx]
        y_fold_train, y_val = y_train_ext[train_idx], y_train_ext[val_idx]
        
        # Oversampling (training set only)
        X_res, y_res = SafeSMOTE().fit_resample(X_fold_train, y_fold_train)
        
        # Training
        model = train_model(X_res, y_res, X_val, y_val)
        
        # Evaluation
        fold_report = evaluate_model(model, X_val, y_val, le, f"Fold {fold + 1} Validation")
        cv_reports.append(fold_report)
        
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        cv_scores.append(acc)
        print(f"Fold {fold + 1} Accuracy: {acc:.4f}")
    
    # Calculate cross-validation metrics
    macro_avg_precision = np.mean([r['macro avg']['precision'] for r in cv_reports])
    macro_avg_recall = np.mean([r['macro avg']['recall'] for r in cv_reports])
    macro_avg_f1 = np.mean([r['macro avg']['f1-score'] for r in cv_reports])
    weighted_avg_precision = np.mean([r['weighted avg']['precision'] for r in cv_reports])
    weighted_avg_recall = np.mean([r['weighted avg']['recall'] for r in cv_reports])
    weighted_avg_f1 = np.mean([r['weighted avg']['f1-score'] for r in cv_reports])
    
    print(f"\n=== Cross-Validation Average Metrics ===")
    print(f"Average CV Accuracy: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")
    print(f"Macro Avg Precision: {macro_avg_precision:.4f}")
    print(f"Macro Avg Recall: {macro_avg_recall:.4f}")
    print(f"Macro Avg F1-score: {macro_avg_f1:.4f}")
    print(f"Weighted Avg Precision: {weighted_avg_precision:.4f}")
    print(f"Weighted Avg Recall: {weighted_avg_recall:.4f}")
    print(f"Weighted Avg F1-score: {weighted_avg_f1:.4f}")
    
    # 5. Full data training
    print("\n=== Full Data Training ===")
    X_res_final, y_res_final = SafeSMOTE().fit_resample(X_train_ext, y_train_ext)
    final_model = train_model(X_res_final, y_res_final, X_test2[:202], y_test2_enc)
    
    # 6. Test set evaluation
    print("\n=== Test Set Evaluation ===")
    test_report = evaluate_model(final_model, X_test2[:202], y_test2_enc, le, "Test Set 2 (Labeled Portion)")
    
    # 7. Generate predictions
    print("\n=== Generating Predictions ===")
    def save_predictions(X_test, filename):
        probas = final_model.predict_proba(X_test)
        np.save(filename, probas.astype(np.float32))
        print(f"{filename}: {probas.shape} (n_samples×n_classes)")
    
    save_predictions(X_test1, 'preds_test1.npy')          # 1000×28
    save_predictions(X_test2[202:], 'preds_test2.npy')    # 1818×28
    
    # 8. Save models and preprocessing objects
    joblib.dump(final_model, 'final_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    joblib.dump(scaler, 'standard_scaler.pkl')
    print("\nModels and preprocessing objects saved: final_model.pkl, label_encoder.pkl, standard_scaler.pkl")

if __name__ == "__main__":
    main()