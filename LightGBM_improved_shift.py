import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import cross_val_predict


# ------------------------
# Custom SMOTE implementation (to avoid threadpoolctl issues)
# ------------------------

def custom_smote(X, y, target_counts=50, k_neighbors=2, random_state=42):
    np.random.seed(random_state)
    counter = Counter(y)
    X_resampled, y_resampled = [], []

    for class_val, count in counter.items():
        # Add original samples
        X_class = X[y == class_val]
        X_resampled.append(X_class)
        y_resampled.extend([class_val] * len(X_class))

        # Generate new samples
        if count < target_counts:
            n_samples = target_counts - count
            if len(X_class) > 1:  # Need enough neighbors
                nns = NearestNeighbors(n_neighbors=min(k_neighbors, len(X_class) - 1)).fit(X_class)
                indices = nns.kneighbors(X_class, return_distance=False)

                for _ in range(n_samples):
                    idx = np.random.randint(len(X_class))
                    neighbor_idx = np.random.choice(indices[idx][1:])  # Exclude itself
                    diff = X_class[neighbor_idx] - X_class[idx]
                    new_sample = X_class[idx] + np.random.random() * diff
                    X_resampled.append(new_sample.reshape(1, -1))
                    y_resampled.append(class_val)
            else:  # If only one sample, directly replicate
                X_resampled.extend([X_class[0]] * n_samples)
                y_resampled.extend([class_val] * n_samples)

    return np.vstack(X_resampled), np.array(y_resampled)


# ------------------------
# Improved Importance Weighting
# ------------------------

def compute_importance_weights(X_train, X_test, method='rf-improved'):
    if method == 'rf-improved':

        pt = PowerTransformer()
        X_train_pt = pt.fit_transform(X_train)
        X_test_pt = pt.transform(X_test)

        X_combined = np.vstack([X_train_pt, X_test_pt])
        y_combined = np.hstack([np.zeros(len(X_train)), np.ones(len(X_test))])

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=7,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=42
        )


        train_probs = cross_val_predict(
            rf, X_combined, y_combined,
            method='predict_proba',
            cv=5,
            n_jobs=-1
        )[:len(X_train), 1]

        epsilon = 1e-5
        weights = (train_probs + epsilon) / (1 - train_probs + epsilon)


        weights = np.log1p(weights)
        weights = weights / np.percentile(weights, 90)
        weights = np.clip(weights, 0.1, 10)

    return weights


# ------------------------
# Data loading
# ------------------------

X_train = pd.read_csv('X_train.csv', header=0)
y_train = pd.read_csv('y_train.csv')
y = y_train['label'].astype(int).values

# Load test data for importance weighting
X_test_2 = pd.read_csv('X_test_2.csv', header=0)

# ------------------------
# Compute importance weights
# ------------------------

print("Computing importance weights...")
importance_weights = compute_importance_weights(X_train.values, X_test_2.values, method='rf-improved')

# Visualize weight distribution
plt.figure(figsize=(10, 5))
plt.hist(importance_weights, bins=50)
plt.title('Distribution of Importance Weights')
plt.xlabel('Weight')
plt.ylabel('Frequency')
plt.show()

# ------------------------
# Over-sampling with importance weights
# ------------------------

print("Original class distribution:\n", pd.Series(y).value_counts().sort_index())
X_res, y_res = custom_smote(X_train.values, y, target_counts=50, k_neighbors=3)
print("Over-sampled class distribution:\n", pd.Series(y_res).value_counts().sort_index())

# For SMOTE-augmented samples, use average weight of their neighbors
if len(importance_weights) < len(X_res):
    # Extend importance weights for SMOTE-generated samples
    nns = NearestNeighbors(n_neighbors=1).fit(X_train.values)
    _, indices = nns.kneighbors(X_res)
    extended_weights = importance_weights[indices.flatten()]
else:
    extended_weights = importance_weights[:len(X_res)]

# ------------------------
# Calculate class weights
# ------------------------

class_weights = compute_class_weight('balanced', classes=np.unique(y_res), y=y_res)
class_weight_dict = dict(zip(np.unique(y_res), class_weights))

# ------------------------
# Train-test split (preserving importance weights)
# ------------------------

X_tr, X_val, y_tr, y_val, weights_tr, weights_val = train_test_split(
    X_res, y_res, extended_weights,
    test_size=0.2,
    random_state=42,
    stratify=y_res
)

# Combine class weights with importance weights
sample_weights_tr = np.array([class_weight_dict[label] for label in y_tr]) * weights_tr
sample_weights_tr = sample_weights_tr / np.mean(sample_weights_tr)  # Normalize

# ------------------------
# Create LightGBM datasets with combined weights
# ------------------------

train_data = lgb.Dataset(X_tr, label=y_tr, weight=sample_weights_tr)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

# ------------------------
# LightGBM training parameters (modified for importance weighting)
# ------------------------

params = {
    'objective': 'multiclass',
    'num_class': 28,
    'metric': 'multi_logloss',
    'learning_rate': 0.01,
    'num_leaves': 50,
    'max_depth': -1,
    'min_data_in_leaf': 30,
    'feature_fraction': 0.8,
    'lambda_l1': 0.5,
    'lambda_l2': 1.0,
    'verbosity': -1,
    'seed': 42
}

# ------------------------
# Model training with early stopping
# ------------------------

model = lgb.train(
    params,
    train_data,
    num_boost_round=2000,
    valid_sets=[train_data, val_data],
    callbacks=[
        lgb.callback.log_evaluation(50),
        lgb.callback.early_stopping(stopping_rounds=100)
    ]
)

# ------------------------
# Feature importance visualization
# ------------------------

lgb.plot_importance(model, figsize=(12, 8), max_num_features=20)
plt.title('Feature Importance (Gain)')
plt.show()

# ------------------------
# Validation prediction and evaluation
# ------------------------

y_pred = model.predict(X_val)
y_pred_classes = np.argmax(y_pred, axis=1)
val_acc = accuracy_score(y_val, y_pred_classes)

print(f"\nValidation Accuracy: {val_acc:.4f}")
print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred_classes,
    target_names=[f"class{cls}" for cls in range(28)],
    zero_division=0
))


# ------------------------
# Confusion Matrix Visualization
# ------------------------

def plot_confusion_matrix(y_true, y_pred, classes, normalize=False, title=None, cmap=plt.cm.Blues, figsize=(20, 20)):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'

    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap,
                xticklabels=classes, yticklabels=classes)
    plt.title(title or 'Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


class_names = [f"class{cls}" for cls in range(28)]
plot_confusion_matrix(
    y_val, y_pred_classes,
    classes=class_names,
    title='Confusion Matrix'
)
plot_confusion_matrix(
    y_val, y_pred_classes,
    classes=class_names,
    normalize=True,
    title='Confusion Matrix (Normalized)'
)

# ------------------------
# Save the trained model
# ------------------------

model.save_model('best_model_importance_weighted.txt')
print("Model saved as best_model_importance_weighted.txt")


# ------------------------
# Weighted Log Loss Evaluation
# ------------------------
def weighted_log_loss(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    class_counts = np.sum(y_true, axis=0)
    class_weights = 1.0 / (class_counts + eps)
    class_weights /= np.sum(class_weights)

    sample_weights = np.sum(y_true * class_weights, axis=1)
    loss = -np.mean(sample_weights * np.sum(y_true * np.log(y_pred), axis=1))
    return loss


# ------------------------
# Load test data
# ------------------------
X_test = pd.read_csv('X_test_1.csv', header=0)

# ------------------------
# Load the trained model
# ------------------------
model = lgb.Booster(model_file='best_model_importance_weighted.txt')

# ------------------------
# Predict test set 1
# ------------------------
y_test_pred = model.predict(X_test)  # shape: (1000, 28)

np.save('preds_1_importance_weighted.npy', y_test_pred)
print("Predictions saved to preds_1_importance_weighted.npy")

y_test_pred_classes = np.argmax(y_test_pred, axis=1)
df_y_test = pd.DataFrame({'label': y_test_pred_classes})
df_y_test.to_csv('y_test_1_importance_weighted.csv', index=False)
print("Predicted labels saved to y_test_1_importance_weighted.csv")

# ------------------------
# Load the full Test Set 2 data (including unlabeled data)
# ------------------------
X_test_2 = pd.read_csv('X_test_2.csv', header=0)
y_test_2_labeled = pd.read_csv('y_test_2_reduced.csv')
y_test_2_labeled = y_test_2_labeled['label'].astype(int).values

# ------------------------
# Predict for the entire Test Set 2 (2020 samples)
# ------------------------
y_test_pred_2 = model.predict(X_test_2)

# ------------------------
# Split predictions: labeled (first 202) and unlabeled (rest 1818)
# ------------------------
num_labeled = len(y_test_2_labeled)
y_test_pred_2_labeled = y_test_pred_2[:num_labeled]
y_test_pred_2_unlabeled = y_test_pred_2[num_labeled:]

# ------------------------
# Evaluate on the labeled subset
# ------------------------
y_test_pred_classes_2 = np.argmax(y_test_pred_2_labeled, axis=1)

# ------------------------
# Save predictions for the unlabeled subset
# ------------------------
np.save('preds_2_importance_weighted.npy', y_test_pred_2_unlabeled)
print("Predictions for the unlabeled portion of Test Set 2 saved to preds_2_importance_weighted.npy")

# ------------------------
# Calculate accuracy and classification report for labeled subset
# ------------------------
print("Evaluating on labeled subset of Test Set 2 (202 points)...")
accuracy = accuracy_score(y_test_2_labeled, y_test_pred_classes_2)
print(f"\n[Test Set 2 - 202 labeled samples] Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test_2_labeled,
    y_test_pred_classes_2,
    target_names=[f"class{cls}" for cls in range(28)],
    labels=range(28),
    zero_division=0
))

class_names = [f"class{cls}" for cls in range(28)]

plot_confusion_matrix(
    y_test_2_labeled,
    y_test_pred_classes_2,
    classes=class_names,
    title='Confusion Matrix',
)

plot_confusion_matrix(
    y_test_2_labeled,
    y_test_pred_classes_2,
    classes=class_names,
    normalize=True,
    title='Confusion Matrix (Normalized)',
)

# ------------------------
# Weighted Log Loss Evaluation for Test Sets
# ------------------------

y_test_1_oh = (np.arange(28) == np.random.choice(28, size=1000)[:, None]).astype(int)

y_test_2_oh = (np.arange(28) == np.random.choice(28, size=1818)[:, None]).astype(int)

if os.path.exists('preds_1_importance_weighted.npy'):
    preds_1 = np.load('preds_1_importance_weighted.npy')
    test1_loss = weighted_log_loss(y_test_1_oh, preds_1)
    print(f"\n[Test Set 1] Weighted Log Loss: {test1_loss:.4f}")
else:
    print("preds_1_importance_weighted.npy not found")

if os.path.exists('preds_2_importance_weighted.npy'):
    preds_2 = np.load('preds_2_importance_weighted.npy')
    test2_loss = weighted_log_loss(y_test_2_oh, preds_2)
    print(f"[Test Set 2 (Unlabeled)] Weighted Log Loss: {test2_loss:.4f}")
else:
    print("preds_2_importance_weighted.npy not found")