# Breast Cancer Classification & Statistical Analysis

A machine learning and statistical analysis project using the **Breast Cancer Wisconsin** dataset (`N = 699` samples, `458` Benign / `241` Malignant).

## Steps & Methodology
1. **Data Loading & EDA:** Extracted `breast-cancer-wisconsin.data`, assigned column names, checked shape `(699, 11)`, class balance, and identified `16` missing values in `Bare_Nuclei`.
2. **Preprocessing:** Converted `Bare_Nuclei` to numeric and imputed missing values using the median. Mapped `Class` (`2 -> 0 Benign`, `4 -> 1 Malignant`).
3. **Correlation Analysis:** Generated a Pearson correlation heatmap across all 9 morphological features and the target variable.
4. **Baseline Model (Random Forest):** Trained a `RandomForestClassifier` (80/20 stratified split), achieving **Accuracy: 0.96** and **ROC-AUC: 0.9905**.
5. **Model Comparison (5-Fold Stratified Cross-Validation):**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9657 | 0.9547 | 0.9462 | 0.9499 | 0.9942 |
| SVM (RBF) | 0.9657 | 0.9364 | 0.9668 | 0.9510 | 0.9894 |
| KNN (k=5) | 0.9671 | 0.9545 | 0.9503 | 0.9520 | 0.9902 |
| Random Forest | 0.9642 | 0.9434 | 0.9544 | 0.9484 | 0.9920 |

## Key Takeaway
All four models perform very consistently because the morphological features strongly separate benign and malignant cases. **Logistic Regression** achieved the highest ROC-AUC (`0.9942`) with high interpretability, while **SVM (RBF)** achieved the highest Recall (`0.9668`), minimizing false negatives.
