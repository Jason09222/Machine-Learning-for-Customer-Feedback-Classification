import os
from collections import Counter
import numpy as np
import pandas as pd
import joblib
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, accuracy_score, log_loss, confusion_matrix)
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.linear_model import LogisticRegression as DomainClf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ------------------------
# Read dataset
# ------------------------
print("Loading data...")
X_train = pd.read_csv('X_train.csv')
y_train = pd.read_csv('y_train.csv')['label'].values
X_test1 = pd.read_csv('X_test_1.csv')
X_test2 = pd.read_csv('X_test_2.csv')
y_test2 = pd.read_csv('y_test_2_reduced.csv')['label'].values

# ------------------------
# Filling missing values
# ------------------------
print("Imputing missing values...")
X_train = X_train.fillna(X_train.mean())
X_test1 = X_test1.fillna(X_train.mean())
X_test2 = X_test2.fillna(X_train.mean())

# ------------------------
# Scaling features
# ------------------------
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test1_scaled = scaler.transform(X_test1)
X_test2_scaled = scaler.transform(X_test2)

# ------------------------
# Split train set and validation set
# ------------------------
print("Splitting train/validation set...")
X_tr, X_val, y_tr, y_val = train_test_split(X_train_scaled, y_train,test_size=0.2,random_state=42,stratify=y_train)

# ------------------------
# SMOTE
# ------------------------
print("Resampling training set...")
counter = Counter(y_tr)
min_count = min(counter.values())
print(" Before resample:", counter)
if min_count >= 2:
    k = min(5, min_count - 1)
    sampler = SMOTE(random_state=42, k_neighbors=k)
    print(f" Using SMOTE(k_neighbors={k})")
else:
    sampler = RandomOverSampler(random_state=42)
    print(" Using RandomOverSampler")
X_res, y_res = sampler.fit_resample(X_tr, y_tr)
print(" After resample:", Counter(y_res))

# ------------------------
# Label Shift
# ------------------------
print("Estimating label shift weights...")
X_cal, _, y_cal, _ = train_test_split(X_res, y_res, test_size=0.9, random_state=0, stratify=y_res)
tmp = LogisticRegression(multi_class='multinomial', solver='lbfgs',max_iter=1000, random_state=0)
tmp.fit(X_cal, y_cal)
y_cal_pred = tmp.predict(X_cal)
C = confusion_matrix(y_cal, y_cal_pred,labels=np.arange(28), normalize='true')
X_t2_unlab = X_test2_scaled[len(y_test2):]
f_hat = tmp.predict_proba(X_t2_unlab).mean(axis=0)
p_test = np.linalg.solve(C.T, f_hat)
p_test = np.clip(p_test, 0, None)
p_test /= p_test.sum()
pi_train = np.bincount(y_res, minlength=28) / len(y_res)
label_w = np.array([p_test[y] / pi_train[y] for y in y_res])
print(f" Label shift weights: mean={label_w.mean():.3f}, "f"min={label_w.min():.3f}, max={label_w.max():.3f}")

# ------------------------
# Covariate Shift
# ------------------------
print("Estimating covariate shift weights...")
dom_clf = DomainClf(solver='lbfgs', max_iter=1000)
X_dom = np.vstack([X_res, X_t2_unlab])
y_dom = np.concatenate([np.zeros(len(X_res)), np.ones(len(X_t2_unlab))])
dom_clf.fit(X_dom, y_dom)
proba_dom = dom_clf.predict_proba(X_res)
p_tr = proba_dom[:, 0]
p_dep = proba_dom[:, 1]
cov_w = np.where(p_tr > 0, p_dep / p_tr, 0)
cov_w /= cov_w.mean()
print(f" Covariate shift weights: mean={cov_w.mean():.3f}, "f"min={cov_w.min():.3f}, max={cov_w.max():.3f}")

# ------------------------
# Merge weight
# ------------------------
combined_w = label_w * cov_w
combined_w /= combined_w.mean()
print("Training final Logistic Regression with combined weights...")
model = LogisticRegression(multi_class='multinomial', solver='lbfgs',class_weight='balanced', max_iter=1000,random_state=42)
model.fit(X_res, y_res, sample_weight=combined_w)

# ------------------------
#  Evaluate on the validation set
# ------------------------
print("\nEvaluating on validation set...")
y_val_pred = model.predict(X_val)
proba_val  = model.predict_proba(X_val)
print(" Accuracy:", accuracy_score(y_val, y_val_pred))
print(classification_report(
    y_val, y_val_pred,
    labels=np.arange(28),
    target_names=[str(i) for i in range(28)],
    zero_division=0
))

val_ce   = log_loss(y_val, proba_val, labels=np.arange(28))
print(f"Validation cross-entropy (log loss): {val_ce:.4f}")

proba_val = model.predict_proba(X_val)
counts = np.bincount(y_val, minlength=28)
cw_val = {i: 1.0/counts[i] if counts[i]>0 else 0 for i in range(28)}
sw_val = np.array([cw_val[y] for y in y_val])
print("Weighted log loss:",log_loss(y_val, proba_val, labels=np.arange(28),sample_weight=sw_val))

# confusion matrix
cm_val = confusion_matrix(y_val, y_val_pred, labels=np.arange(28))
plt.figure(figsize=(10,8), facecolor='white')
sns.heatmap(
    cm_val,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=True,
    linewidths=0.5,
    linecolor='gray',
    square=True,
    xticklabels=[str(i) for i in range(28)],
    yticklabels=[str(i) for i in range(28)]
)
plt.title('Confusion Matrix: Validation Set')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

# ------------------------
#  Evaluate on the Test2
# ------------------------
print("\n=== Test2[:202] Evaluation ===")
X_t2_lab = X_test2_scaled[:len(y_test2)]
proba_t2  = model.predict_proba(X_t2_lab)
y_t2_pred = np.argmax(proba_t2, axis=1) 

print("Accuracy:", accuracy_score(y_test2, y_t2_pred))
print(classification_report(
    y_test2, y_t2_pred,
    labels=np.arange(28),
    target_names=[str(i) for i in np.arange(28)],
    zero_division=0
))

uniform_w = np.ones_like(y_test2, dtype=float)
uniform_w /= uniform_w.sum()
test2_ce_uniform = log_loss(
    y_test2,
    proba_t2,
    labels=np.arange(28),
    sample_weight=uniform_w
)
print(f"Test2[:202] uniform-weight log loss: {test2_ce_uniform:.4f}")

cm_t2 = confusion_matrix(y_test2, y_t2_pred, labels=np.arange(28))
plt.figure(figsize=(10,8), facecolor='white')
sns.heatmap(
    cm_t2,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=True,
    linewidths=0.5,
    linecolor='gray',
    square=True,
    xticklabels=[str(i) for i in range(28)],
    yticklabels=[str(i) for i in range(28)]
)
plt.title('Confusion Matrix: Test2 First 202 Samples')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

# ------------------------
# Save
# ------------------------
np.save('preds_1.npy', model.predict_proba(X_test1_scaled).astype(np.float32))
np.save('preds_2.npy', model.predict_proba(X_t2_unlab).astype(np.float32))
print("Saved preds_1.npy and preds_2.npy")
joblib.dump(model, 'final_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved.")