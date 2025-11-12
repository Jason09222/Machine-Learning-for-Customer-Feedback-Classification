import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
import sys
from time import time
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from concurrent.futures import ThreadPoolExecutor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


def weighted_loss(y_true, y_pred, eps=1e-7, min_weight=1e-2):
    y_pred = np.clip(y_pred, eps, 1 - eps)

    if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
        n_classes = y_pred.shape[1]
        y_true_onehot = np.zeros((len(y_true), n_classes))
        y_true_onehot[np.arange(len(y_true)), y_true.astype(int)] = 1
        y_true = y_true_onehot

    class_counts = np.sum(y_true, axis=0)

    class_weights = np.ones_like(class_counts) * min_weight
    present_classes = class_counts > 0
    class_weights[present_classes] = 1.0 / (class_counts[present_classes] + eps)

    class_weights /= np.sum(class_weights)


    sample_weights = np.sum(y_true * class_weights, axis=1)
    loss = -np.mean(sample_weights * np.sum(y_true * np.log(y_pred), axis=1))
    return loss


# ==================== Environment Check ====================
def check_environment():
    """Verify required packages are installed"""
    required = {
        'imbalanced-learn': 'imblearn',
        'xgboost': 'xgboost',
        'scikit-learn': 'sklearn',
        'seaborn': 'seaborn'
    }

    missing = []
    for pkg, mod in required.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"\n[ERROR] Missing required packages: {', '.join(missing)}")
        print("Please install with:")
        print(f"pip install {' '.join(missing)}")
        sys.exit(1)


# ==================== Data Preparation ====================
def load_data():
    """Load and standardize data dimensions"""
    try:

        X_train = pd.read_csv("X_train.csv", header=0)
        X_test1 = pd.read_csv("X_test_1.csv", header=0)
        X_test2 = pd.read_csv("X_test_2.csv", header=0)


        y_train = pd.read_csv("y_train.csv", header=0)['label'].values
        y_test2 = pd.read_csv("y_test_2_reduced.csv", header=0)['label'].values[:202]


        X_train = X_train.astype(float).values
        X_test1 = X_test1.astype(float).values
        X_test2 = X_test2.astype(float).values

        # Standardize feature dimensions
        min_features = min(X_train.shape[1], X_test1.shape[1], X_test2.shape[1])
        X_train = X_train[:, :min_features]
        X_test1 = X_test1[:, :min_features]
        X_test2 = X_test2[:, :min_features]

        # Standardize data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test1 = scaler.transform(X_test1)
        X_test2 = scaler.transform(X_test2)

        # Label encoding
        le = LabelEncoder()
        le.fit(np.arange(28))
        y_train = le.transform(y_train)
        y_test2 = le.transform(y_test2)

        print("\n=== Data Statistics ===")
        print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Test1: {X_test1.shape[0]} unlabeled samples")
        print(f"Test2: First {len(y_test2)} labeled, remaining {X_test2.shape[0] - len(y_test2)} unlabeled")
        print("Class distribution:", sorted(Counter(y_train).items()))

        return X_train, y_train, X_test1, X_test2, y_test2, scaler, le
    except Exception as e:
        print(f"\n[Data Loading Error] Reason: {str(e)}")
        sys.exit(1)


# ==================== Model Definition ====================
class ThreeLevelEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, n_jobs=-1, random_state=42):
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.classes_ = None
        self.weights_ = None
        self.scaler_ = None
        self.le_ = None

        # First-level models
        self.base_models = [
            ('xgb', XGBClassifier(
                objective='multi:softprob',
                eval_metric='mlogloss',
                n_estimators=280,
                max_depth=6,
                learning_rate=0.03,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=1.5,
                random_state=random_state,
                n_jobs=1
            )),
            ('brf', BalancedRandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_split=5,
                class_weight='balanced_subsample',
                sampling_strategy='auto',
                replacement=True,
                random_state=random_state,
                n_jobs=1
            ))
        ]

        # Second-level Stacking
        self.stacker = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=n_jobs
        )

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        start_time = time()

        # Level 1: Train base models in parallel
        print("\n=== Training Level 1: Base Models ===")
        with ThreadPoolExecutor(max_workers=min(2, self.n_jobs)) as executor:
            futures = []
            for name, model in self.base_models:
                model_clone = clone(model)
                if name == 'xgb':
                    model_clone.set_params(num_class=len(self.classes_))
                futures.append(executor.submit(self._train_single_model, name, model_clone, X, y))

            self.base_models_ = {}
            for future, (name, _) in zip(futures, self.base_models):
                try:
                    self.base_models_[name] = future.result()
                except Exception as e:
                    print(f"{name} training failed: {str(e)}")
                    raise

        # Level 2: Generate meta-features
        print("\n=== Training Level 2: Stacking ===")
        meta_features = self._generate_meta_features(X)
        self.stacker.fit(meta_features, y)

        # Level 3: Weight calibration
        print("\n=== Training Level 3: Weight Calibration ===")
        self._calibrate_weights(X, y)

        print(f"\nTotal training time: {time() - start_time:.2f} seconds")
        return self

    def _train_single_model(self, name, model, X, y):
        """Train individual base model"""
        print(f"Training {name}...")
        start_time = time()

        if name == 'xgb':
            # Calculate sample weights for XGBoost
            class_counts = np.bincount(y)
            class_weights = len(y) / (len(self.classes_) * (class_counts + 1))
            sample_weights = np.array([class_weights[c] for c in y])
            model.fit(X, y, sample_weight=sample_weights)
        else:
            model.fit(X, y)

        print(f"{name} training completed | Time: {time() - start_time:.2f} seconds")
        return model

    def _generate_meta_features(self, X):
        """Generate meta-features for stacking"""
        return np.column_stack([
            model.predict_proba(X)
            for name, model in self.base_models_.items()
        ])

    def _calibrate_weights(self, X, y):
        kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        losses = []

        # Evaluate base models
        for name, model in self.base_models_.items():
            fold_losses = []
            for train_idx, val_idx in kf.split(X, y):
                model_clone = clone(model)
                model_clone.fit(X[train_idx], y[train_idx])
                proba = model_clone.predict_proba(X[val_idx])
                fold_losses.append(weighted_loss(y[val_idx], proba))
            losses.append(np.mean(fold_losses))

        # Evaluate stacking model
        meta_features = np.zeros((len(y), len(self.classes_) * len(self.base_models_)))
        for train_idx, val_idx in kf.split(X, y):
            # Retrain base models
            fold_models = []
            for name, model in self.base_models_.items():
                m = clone(model)
                m.fit(X[train_idx], y[train_idx])
                fold_models.append(m)

            # Generate meta-features
            meta_features[val_idx] = np.column_stack([
                m.predict_proba(X[val_idx]) for m in fold_models
            ])

        # Train stacker
        self.stacker.fit(meta_features, y)

        # Evaluate stacker
        stack_loss = np.mean([
            weighted_loss(y[val_idx], self.stacker.predict_proba(meta_features[val_idx]))
            for _, val_idx in kf.split(X, y)
        ])
        losses.append(stack_loss)

        # Weight normalization (with smoothing)
        inv_losses = 1 / (np.array(losses) + 1e-3)
        self.weights_ = dict(zip(
            list(self.base_models_.keys()) + ['stack'],
            inv_losses / inv_losses.sum()
        ))
        print("Calibrated model weights:", self.weights_)

    def predict_proba(self, X):
        """Ensure 28-class probability output"""
        check_is_fitted(self)
        X = check_array(X)

        probas = {}
        for name, model in self.base_models_.items():
            # Ensure each base model outputs 28-class probabilities
            probas[name] = model.predict_proba(X)[:, :28]

        meta_features = np.column_stack(list(probas.values()))
        probas['stack'] = self.stacker.predict_proba(meta_features)[:, :28]

        final_proba = np.zeros((X.shape[0], 28))
        for name, weight in self.weights_.items():
            final_proba += weight * probas[name][:, :28]

        return final_proba

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(self, X, y_true, le, dataset_name='Test'):
        """Enhanced evaluation method"""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)

        # Decode labels
        y_true_decoded = le.inverse_transform(y_true)
        y_pred_decoded = le.inverse_transform(y_pred)

        full_labels = np.arange(28)
        cm = confusion_matrix(y_true_decoded, y_pred_decoded, labels=full_labels)

        metrics = {
            'dataset': dataset_name,
            'accuracy': accuracy_score(y_true, y_pred),
            'weighted_loss': weighted_loss(y_true, y_proba),
            'confusion_matrix': cm,
            'class_report': classification_report(
                y_true_decoded,
                y_pred_decoded,
                labels=full_labels,
                output_dict=True,
                zero_division=0
            )
        }
        # Print report
        print(f"\nWeighted Loss: {metrics['weighted_loss']:.4f}")
        print(f"\n=== {dataset_name} Classification Report ===")
        print(pd.DataFrame(metrics['class_report']).transpose().round(2))

        # Plot confusion matrix
        self.plot_confusion_matrix(
            cm,
            classes=full_labels,
            title=f"{dataset_name} Confusion Matrix"
        )

        return metrics

    @staticmethod
    def plot_confusion_matrix(cm, classes, title, filename=None):
        """Optimized confusion matrix visualization for 28 classes"""
        plt.figure(figsize=(15, 13))

        # Create labeled DataFrame for better display
        cm_df = pd.DataFrame(cm,
                             index=[f"True {i}" for i in classes],
                             columns=[f"Pred {i}" for i in classes])

        # Enhanced heatmap visualization
        sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues",
                    cbar=False, annot_kws={"size": 8})

        plt.title(title, pad=20)
        plt.xlabel("Predicted Label", labelpad=15)
        plt.ylabel("True Label", labelpad=15)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()

        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()


# ==================== Main Pipeline ====================
def main():
    # Environment check
    check_environment()

    # 1. Load data
    X_train, y_train, X_test1, X_test2, y_test2, scaler, le = load_data()

    # 2. Cross-validation training
    print("\n=== Cross-Validation Training ===")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_reports = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"\nFold {fold + 1}")

        # Initialize model
        ensemble = ThreeLevelEnsemble(n_jobs=4, random_state=42)

        # Training
        ensemble.fit(X_train[train_idx], y_train[train_idx])

        # Evaluation
        fold_metrics = ensemble.evaluate(
            X_train[val_idx], y_train[val_idx], le,
            f"Fold {fold + 1} Validation"
        )
        cv_reports.append(fold_metrics['class_report'])

    # Calculate cross-validation metrics
    print("\n=== Cross-Validation Metrics ===")
    avg_metrics = {
        'precision': np.mean([r['weighted avg']['precision'] for r in cv_reports]),
        'recall': np.mean([r['weighted avg']['recall'] for r in cv_reports]),
        'f1': np.mean([r['weighted avg']['f1-score'] for r in cv_reports]),
        'accuracy': np.mean([r['accuracy'] for r in cv_reports])
    }
    print(f"Accuracy: {avg_metrics['accuracy']:.4f}")
    print(f"Weighted Avg Precision: {avg_metrics['precision']:.4f}")
    print(f"Weighted Avg Recall: {avg_metrics['recall']:.4f}")
    print(f"Weighted Avg F1: {avg_metrics['f1']:.4f}")

    # 3. Full data training
    print("\n=== Full Data Training ===")
    final_ensemble = ThreeLevelEnsemble(n_jobs=4, random_state=42)
    final_ensemble.fit(X_train, y_train)

    # 4. Test set evaluation
    print("\n=== Test Set Evaluation ===")
    test_metrics = final_ensemble.evaluate(
        X_test2[:len(y_test2)], y_test2, le,
        "Test Set 2 (Labeled Portion)"
    )

    # 5. Generate predictions
    print("\n=== Generating Predictions ===")
    test1_proba = final_ensemble.predict_proba(X_test1)
    test2_unlabeled_proba = final_ensemble.predict_proba(X_test2[len(y_test2):])

    np.save('preds_test1.npy', test1_proba.astype(np.float32))
    np.save('preds_test2.npy', test2_unlabeled_proba.astype(np.float32))
    print("Predictions saved: preds_test1.npy, preds_test2.npy")

    # 6. Save models
    joblib.dump(final_ensemble, 'ensemble_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(le, 'label_encoder.joblib')
    print("\nModels and preprocessors saved successfully")


if __name__ == "__main__":
    main()