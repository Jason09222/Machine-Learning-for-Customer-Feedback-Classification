
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------ Gradient Reversal Layer ------------------
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

class GradientReversal(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha
    def forward(self, x):
        return GRL.apply(x, self.alpha)

# ------------------ DANN Model ------------------
class DANN(nn.Module):
    def __init__(self, input_dim=300, hidden_dim=128, num_classes=28):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.label_classifier = nn.Sequential(
            nn.Linear(hidden_dim, num_classes)
        )
        self.domain_classifier = nn.Sequential(
            GradientReversal(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x, alpha=1.0):
        feat = self.feature(x)
        class_out = self.label_classifier(feat)
        domain_out = self.domain_classifier[0](feat)  # GRL with alpha
        domain_out = self.domain_classifier[1:](domain_out)
        return class_out, domain_out

# ------------------ Load and prepare data ------------------
print("Loading data...")
x_train = pd.read_csv("x_train_sorted.csv")
X = x_train.drop(columns=["label", "original_index"]).values
y = x_train["label"].values

X_test1 = pd.read_csv("X_test_1.csv").values
X_test2 = pd.read_csv("X_test_2.csv").values
y_test2_reduced = pd.read_csv("y_test_2_reduced.csv").values.ravel()

X_test2_labeled = X_test2[:202]
X_test2_unlabeled = X_test2[202:]

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test1 = scaler.transform(X_test1)
X_test2_labeled = scaler.transform(X_test2_labeled)
X_test2_unlabeled = scaler.transform(X_test2_unlabeled)

# ------------------ Tensor setup ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

X_test2_unlabeled_tensor = torch.tensor(X_test2_unlabeled, dtype=torch.float32)
X_test2_labeled_tensor = torch.tensor(X_test2_labeled, dtype=torch.float32)
y_test2_tensor = torch.tensor(y_test2_reduced, dtype=torch.long)

domain_label_train = torch.zeros(len(X), dtype=torch.long)
domain_label_test = torch.ones(len(X_test2_unlabeled), dtype=torch.long)
domain_data = torch.cat([X_tensor, X_test2_unlabeled_tensor], dim=0)
domain_labels = torch.cat([domain_label_train, domain_label_test], dim=0)

# ------------------ DataLoaders ------------------
label_dataset = TensorDataset(X_tensor, y_tensor)
domain_dataset = TensorDataset(domain_data, domain_labels)

label_loader = DataLoader(label_dataset, batch_size=64, shuffle=True)
domain_loader = DataLoader(domain_dataset, batch_size=64, shuffle=True)

# ------------------ Train DANN ------------------
model = DANN(input_dim=300, hidden_dim=128, num_classes=28).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion_class = nn.CrossEntropyLoss()
criterion_domain = nn.CrossEntropyLoss()

epochs = 20
for epoch in range(epochs):
    model.train()
    label_iter = iter(label_loader)
    domain_iter = iter(domain_loader)
    n_batches = min(len(label_iter), len(domain_iter))
    total_class_loss, total_domain_loss = 0, 0

    for _ in range(n_batches):
        x_label, y_label = next(label_iter)
        x_domain, y_domain = next(domain_iter)

        x_label, y_label = x_label.to(device), y_label.to(device)
        x_domain, y_domain = x_domain.to(device), y_domain.to(device)

        class_output, _ = model(x_label)
        _, domain_output = model(x_domain, alpha=1.0)

        loss_class = criterion_class(class_output, y_label)
        loss_domain = criterion_domain(domain_output, y_domain)

        loss = loss_class + loss_domain
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_class_loss += loss_class.item()
        total_domain_loss += loss_domain.item()

    print(f"Epoch {epoch+1}/{epochs} - Label Loss: {total_class_loss:.4f} - Domain Loss: {total_domain_loss:.4f}")

# ------------------ Evaluation on test2[:202] ------------------
model.eval()
with torch.no_grad():
    preds = model(X_test2_labeled_tensor.to(device))[0]
    pred_labels = preds.argmax(dim=1).cpu().numpy()

print("Test2[:202] Accuracy:", accuracy_score(y_test2_reduced, pred_labels))
print(classification_report(y_test2_reduced, pred_labels))

# Confusion matrix
conf_mat = confusion_matrix(y_test2_reduced, pred_labels)
plt.figure(figsize=(10, 8))
sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - DANN on Test2[:202]")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("dann_confusion_matrix_test2_202.png")
