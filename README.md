## The more details can be refer to [9417-group Q7 report.pdf](https://github.com/user-attachments/files/23493498/9417-group.Q7.report.pdf)

# Customer Feedback Classification Project Group Q7

This project uses the ​**DANN model from SETI_EfficientUnet + DANN + Classifier** ([available on Kaggle](https://www.kaggle.com/code/woosungyoon/seti-efficientunet-dann-classifier))
## Overview
This project addresses class imbalance and distributional shifts in customer feedback data.
We integrate deep learning, traditional classifiers, and an advanced three-level Stacking Ensemble
to achieve robust classification across 28 categories.

The major methods include:
- CNN-DANN: CNN-based Domain-Adversarial Neural Network
- LightGBM with importance weighting
- Logistic Regression with label & covariate shift correction
- XGBoost with SafeSMOTE enhancement
- SVM-based DANN model
- Three-Level Stacking Ensemble (Main focus)

## Main Components

| Script | Purpose |
|:---|:---|
| EDA.py | Exploratory Data Analysis (class imbalance, feature importance) |
| distribution_shift_analysis.py | Visual analysis of label shift and covariate shift |
| CNN-DANN.py | CNN-based domain-adversarial neural network to adapt to distribution shift |
| LightGBM_improved_shift.py | LightGBM model with custom SMOTE and importance weighting |
| Logistic Regression.py | Logistic Regression correcting both label and covariate shifts |
| XGBoost.py | XGBoost classifier with safe oversampling and evaluation |
| SVM.py | Domain adaptation using a simple DANN model (linear layers) |
| Stacking.py | Three-Level Stacking Ensemble combining multiple models |

## Final Model: Stacking.py

Stacking.py defines a three-level ensemble:
- Level 1: Base Models (XGBoostClassifier, BalancedRandomForestClassifier)
- Level 2: Meta-Learner (Logistic Regression stacking model)
- Level 3: Model Weight Calibration (based on validation weighted loss)

## Key Features

- Handles class imbalance via class weights and balanced models
- Handles distribution shift by training on both original and shifted datasets
- Parallel training of base models
- Weighted loss (using inverse class frequency)
- Cross-validation integrated into training
- Flexible prediction with calibrated weights across models
- Detailed evaluation reports (Accuracy, F1-Score, Weighted Log Loss, Confusion Matrix)

## Environment Requirements

Please make sure the following Python packages are installed before running the project:

- numpy
- pandas
- scikit-learn
- xgboost
- imbalanced-learn
- seaborn
- matplotlib
- joblib

You can install them via:

```bash
pip install numpy pandas scikit-learn xgboost imbalanced-learn seaborn matplotlib joblib
```

## How to Run

1. Install requirements (see above).
2. Ensure the following data files are prepared:
   - X_train.csv
   - y_train.csv
   - X_test_1.csv
   - X_test_2.csv
   - y_test_2_reduced.csv
3. Run the main pipeline:

```bash
python Stacking.py
```

4. Outputs:
   - preds_test1.npy (for X_test_1)
   - preds_test2.npy (for X_test_2 unlabeled part)

## Evaluation Metrics

All models (especially Stacking) are evaluated with:
- Macro/Weighted Precision, Recall, F1
- Weighted Cross-Entropy Loss
- Confusion Matrix

## Directory Structure

```
.
├── CNN-DANN.py
├── distribution_shift_analysis.py
├── EDA.py
├── LightGBM_improved_shift.py
├── Logistic Regression.py
├── SVM.py
├── Stacking.py
├── XGBoost.py
├── X_train.csv
├── y_train.csv
├── X_test_1.csv
├── X_test_2.csv
├── y_test_2_reduced.csv
└── README.md
```

## Notes

- Stacking.py automatically checks your environment.
- All models use normalized features and consistent label encoding.
- Importance weighting corrects data distribution drift.
- Final model trained on full dataset after cross-validation.
- Early stopping and balanced sampling prevent overfitting.
