import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os
import matplotlib.pyplot as plt
import numpy as np
# Label shift recognization
# Get the dataset.
x_train = pd.read_csv("X_train.csv").values
y_train = pd.read_csv("y_train.csv").values.flatten()
x_test_1 = pd.read_csv("X_test_1.csv").values
x_test_2 = pd.read_csv("X_test_2.csv").values
y_test_2 = pd.read_csv("y_test_2_reduced.csv").values.flatten()


def plot_label_shift(y_train, y_test, class_count, class_names=None):
    # Calculate the data distribution
    train_dist = np.bincount(y_train, minlength=class_count) / len(y_train)
    test_dist = np.bincount(y_test, minlength=class_count) / len(y_test)

    x = np.arange(class_count)
    plt.figure(figsize=(10, 6))
    plt.bar(x - 0.2, train_dist, width=0.4, label='Train Distribution')
    plt.bar(x + 0.2, test_dist, width=0.4, label='Test Distribution')

    if class_names:
        plt.xticks(x, class_names, rotation=90)
    else:
        plt.xticks(x, [str(i) for i in range(class_count)])

    plt.xlabel("Class")
    plt.ylabel("Normalized Frequency")
    plt.title("y_train/y_test_2_reduced Label Distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_label_shift(y_train, y_test_2, 28)


##############################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# Covariate shift recognization.
x_train = pd.read_csv("X_train.csv").values
x_test_2 = pd.read_csv("X_test_2.csv").values

# target domain without labels:
x_target_unlabeled = x_test_2[202:]

# Apply the normalization.
scaler = MinMaxScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_target_scaled = scaler.transform(x_target_unlabeled)

# PCA Dimensionality Reduction.
pca = PCA(n_components=2)
x_train_pca = pca.fit_transform(x_train_scaled)
x_target_pca = pca.transform(x_target_scaled)

# Plot the diagram to check the exsitance of Covariate shift.
plt.figure(figsize=(6, 4))
plt.scatter(x_train_pca[:, 0], x_train_pca[:, 1], color='blue', alpha=0.3, label="Source Domain (X_train)")
plt.scatter(x_target_pca[:, 0], x_target_pca[:, 1], color='red', alpha=0.5, label="Target Domain (X_test_2[202:])")
plt.title("X_train/X_test_2[202:] PCA Projection")
plt.xlabel("Projection Axis 1")
plt.ylabel("Projection Axis 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()