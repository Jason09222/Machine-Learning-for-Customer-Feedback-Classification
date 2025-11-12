#class imbalance
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
X_train = pd.read_csv('Group Project - Data-20250409/X_train.csv')
y_train = pd.read_csv('Group Project - Data-20250409/y_train.csv')
y = y_train["label"]
class_counts = y.value_counts().sort_index()

plt.figure(figsize=(12, 6))
class_counts.plot(kind="bar", color="skyblue")
plt.title("Distribution of categories in y_train")
plt.xlabel("Category Label")
plt.ylabel("Sample size")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#mutual information scores
mi_scores = mutual_info_classif(X_train, y, random_state=42)
mi_series = pd.Series(mi_scores, index=X_train.columns)

mi_series = mi_series.sort_values(ascending=False)
top_features = mi_series.head(300)

plt.figure(figsize=(30, 10))
top_features.plot(kind="bar", color="salmon")
plt.title("Predictive features based on mutual information score")
plt.xlabel("Feature Name")
plt.ylabel("Mutual Information Score")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()