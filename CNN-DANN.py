# Our code loads the given CSV files, builds a DANN model based on CNN, and trains it to classify across 28 categories while adapting to distribution shift.
# Cross Entrophy (no SMOTE) with pred_1 pred_2 and Black-box Importance Weighting (BIW)
# Use the similar DANN model as https://www.kaggle.com/code/woosungyoon/seti-efficientunet-dann-classifier
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

# Read all datasets and trnaform them to NumPy data type.
x_train = pd.read_csv("X_train.csv").values
y_train = pd.read_csv("y_train.csv").values.flatten()
x_test_1 = pd.read_csv("X_test_1.csv").values
x_test_2 = pd.read_csv("X_test_2.csv").values
y_test_2 = pd.read_csv("y_test_2_reduced.csv").values.flatten()
# print("Unique labels before encoding:", np.unique(y_train))

# Ensure encoding and calculate the total class num.
y_encoder = LabelEncoder()
y_encoder.fit(np.concatenate([y_train, y_test_2]))
class_count = len(y_encoder.classes_)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DANN Domain Labels setting.
# First we define the Source Domain:
X_source, y_source = x_train, y_train
# Then the target domain:
X_target = x_test_2[202:]
# assign lable 0 to the source domain samples.
domain_source = np.zeros(len(X_source))
# assign lable 1 to the target domain samples.
domain_target = np.ones(len(X_target))

# combine the source domain and target domain.
X_all = np.vstack([X_source, X_target])
# use to prevent should not contribute to classification loss.
y_all = np.concatenate([y_source, [-1] * len(X_target)])
# creates the domain labels (0 for source domain, 1 for target domain).
domain_all = np.concatenate([domain_source, domain_target])

class DANNTextDataset(Dataset):
    def __init__(self, X, y, domain):
        # tranform to PyTorch Tensors.
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.domain = torch.tensor(domain, dtype=torch.long)
    # Get samples nums.
    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.domain[idx]

train_dataset = DANNTextDataset(X_all, y_all, domain_all)
# wrap it into PyTorch dataloader.
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Use the same GradReverse as kaggle.
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamda):
        ctx.lamda = lamda
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lamda, None

# DANN+CNN model:
class DANN_CNN(nn.Module):
    def __init__(self, input_dim, class_count):
        super().__init__()
        # Extract the features, we let kernal size=3 and padding to 1.
        self.feature = nn.Sequential(
            nn.Conv1d(input_dim, 100, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten()
        )
        # Classs classifier:
        self.class_classifier = nn.Sequential(
            nn.Linear(100, 128),
            nn.ReLU(),
            nn.Linear(128, class_count)
        )
        # Domain classifier:
        self.domain_classifier = nn.Sequential(
            nn.Linear(100, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
    # Forward propagation.
    def forward(self, x, lambda_=0.0, with_domain=True):
        x = x.unsqueeze(2)
        feat = self.feature(x)
        class_output = self.class_classifier(feat)
        # if use the domain classifier.
        if with_domain:
            reverse_feat = GradReverse.apply(feat, lambda_)
            domain_output = self.domain_classifier(reverse_feat)
            return class_output, domain_output, feat
        else:
            return class_output, None, feat

# Compute class weights (imbalance handling)
# We use class weight to solve the dataset imbalance issue:
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_source), y=y_source)
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

# Black-box importance weights method:
# Bulid a CNN-DANN model, but we just train the domain classifier.
model_for_biw = DANN_CNN(input_dim=300, class_count=class_count).to(device)
optimizer_biw = torch.optim.Adam(model_for_biw.parameters(), lr=1e-3)
# We use normal cross entropy.
criterion_domain = nn.CrossEntropyLoss()

# Train domain classifier, we use 10 epoch.
for epoch in range(10):
    model_for_biw.train()
    for X, y, d in train_loader:
        X, d = X.to(device), d.to(device)
        # lambda_= 1.0 enables GRL, inverting gradients during backpropagation.
        _, domain_pred, _ = model_for_biw(X, lambda_=1.0, with_domain=True)
        # Compute the loss for domain classification
        loss_domain = criterion_domain(domain_pred, d)
        optimizer_biw.zero_grad()
        loss_domain.backward()
        optimizer_biw.step()

# Extract importance weights from our domain classifier
importance_weights = []
model_for_biw.eval()
with torch.no_grad():
    for X, y, d in train_loader:
        X = X.to(device)
        # We only extract the features, which we will skip domain classifier to double use GRL.
        _, _, feats = model_for_biw(X, with_domain=False)
        # Obtain the soft probabilities.
        domain_logits = model_for_biw.domain_classifier(feats)
        domain_probs = torch.softmax(domain_logits, dim=1)
        # Avoid division by zero.
        importance = (domain_probs[:, 1] / (domain_probs[:, 0] + 1e-6)).detach().cpu()
        importance_weights.extend(importance.tolist())
# Convert the importance weight to a tensor.
importance_weights = torch.tensor(importance_weights, dtype=torch.float32).to(device)

# Final training with BIW weights and class weight.
def importance_weighted_loss(pred, target, weights):
    loss_per_sample = F.cross_entropy(pred, target, reduction='none')
    # Return average value.
    return (loss_per_sample * weights).mean()

# Define the DANN+CNN model.
model = DANN_CNN(input_dim=300, class_count=class_count).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Model Training stage, we use 10 epoch:
for epoch in range(10):
    model.train()
    total_loss, total_cls, total_dom = 0, 0, 0
    for i, (X, y, d) in enumerate(train_loader):
        X, y, d = X.to(device), y.to(device), d.to(device)
        # Set the inversion strength of GRL to 0.1
        lambda_ = 0.1
        pred_class, pred_domain, _ = model(X, lambda_, with_domain=True)
        # We use mask to only take in account the target domain that has the label.
        mask = y != -1
        batch_weights = importance_weights[i * 64:(i + 1) * 64][mask]
        # Calculate the class loss.
        loss_class = importance_weighted_loss(pred_class[mask], y[mask], batch_weights)
        # Calculate the domain loss.
        loss_domain = criterion_domain(pred_domain, d)
        # Combine and get the total loss.
        loss = loss_class + loss_domain

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_cls += loss_class.item()
        total_dom += loss_domain.item()

    print(f"Epoch {epoch+1}")


# Weighted Cross-Entropy Loss Function
def weighted_log_loss(y_true, y_pred, epsilon=1e-9):
#   """
#  Compute the weighted cross - entropy (log loss ) given true labels and predicted
# probabilities .
# Parameters :
#  - y_true : (N, C) One - hot encoded true labels
#  - y_pred : (N, C) Predicted probabilities
#  Returns :
#  - Weighted log loss ( scalar ).
#  """
    class_counts = np.sum(y_true, axis=0)
    class_weights = np.zeros_like(class_counts, dtype=np.float32)
    nonzero_mask = class_counts > 0
    class_weights[nonzero_mask] = 1.0 / class_counts[nonzero_mask]
    class_weights /= np.sum(class_weights)
    sample_weights = np.sum(y_true * class_weights, axis=1)
    y_pred_clipped = np.clip(y_pred, epsilon, 1.0)
    loss = -np.mean(sample_weights * np.sum(y_true * np.log(y_pred_clipped), axis=1))
    return loss

# Evaluation on y_test_2_reduced:
model.eval()
with torch.no_grad():
    X_eval = torch.tensor(x_test_2[:202], dtype=torch.float32).to(device)
    y_eval = torch.tensor(y_test_2, dtype=torch.long).cpu().numpy()

    pred_logits = model(X_eval, with_domain=False)[0]
    preds = pred_logits.argmax(dim=1).cpu().numpy()

    print("\nCNN_DANN Classification Report (Test Set 2 - First 202 labeled samples):")
    print(classification_report(
        y_eval, preds,
        labels=np.arange(class_count),
        target_names=[str(cls) for cls in y_encoder.classes_],
        zero_division=0
    ))

    macro_f1 = f1_score(y_eval, preds, average='macro')
    weighted_f1 = f1_score(y_eval, preds, average='weighted')
    acc = accuracy_score(y_eval, preds)
    print(f"\nSummary Metrics:\nMacro-F1: {macro_f1:.4f}  |  Weighted-F1: {weighted_f1:.4f}  |  Accuracy: {acc:.4f}")

    cm = confusion_matrix(y_eval, preds, labels=np.arange(class_count))
    plt.figure(figsize=(10, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[str(cls) for cls in y_encoder.classes_],
                yticklabels=[str(cls) for cls in y_encoder.classes_])
    plt.title("CNN_DANN Confusion Matrix on Test Set 2 (First 202 labeled)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


    y_eval_ohe = np.eye(class_count)[y_eval]  # one-hot
    y_pred_probs = torch.softmax(pred_logits, dim=1).cpu().numpy()
    weighted_loss = weighted_log_loss(y_eval_ohe, y_pred_probs)
    print(f"\ny_test_2_reduced Weighted Cross-Entropy Loss: {weighted_loss:.4f}")

with torch.no_grad():
    # generate the preds_1(based on x_test1) and preds_2 files(based on x_test_2[202:]):
    X_test1 = torch.tensor(x_test_1, dtype=torch.float32).to(device)
    probs_test1 = torch.softmax(model(X_test1, with_domain=False)[0], dim=1).cpu().numpy()
    np.save("preds_1.npy", probs_test1)

    X_test2_unlabeled = torch.tensor(x_test_2[202:], dtype=torch.float32).to(device)
    probs_test2 = torch.softmax(model(X_test2_unlabeled, with_domain=False)[0], dim=1).cpu().numpy()
    np.save("preds_2.npy", probs_test2)


# === Evaluation with submission-style npy files ===
# Load the preds_1 and preds_2.
preds_1 = np.load("preds_1.npy")
preds_2 = np.load("preds_2.npy")

# # you do not have access to either , here are RANDOMLY generated ohe labels to ensure code runs
y_test_1_ohe = (np.arange (28) == np.random.choice (28 , size =1000) [: , None]).astype(int)
y_test_2_ohe = (np.arange (28) == np.random.choice (28 , size =1818) [: , None]).astype (int)

# calculate the corresponding weighted_log_loss.
loss_1 = weighted_log_loss(y_test_1_ohe, preds_1)
loss_2 = weighted_log_loss(y_test_2_ohe, preds_2)

print(f"CNN_DANN Weighted Log Loss on Test Set 1: {loss_1:.4f}")
print(f"CNN_DANN Weighted Log Loss on Test Set 2: {loss_2:.4f}")

2 # Check if preds_1 is of size 1000 x28 and preds_2 is of size 1818 x28.
if preds_1.shape != (1000 , 28) :
  raise ValueError (f" preds_1 has size { preds_1.shape } , but expected 1000 x28")
else :
  print("\nCorrect")

if preds_2.shape != (1818 , 28) :
  raise ValueError (f" preds_2 has size { preds_2.shape } , but expected 1818 x28")
else :
  print("\nCorrect")