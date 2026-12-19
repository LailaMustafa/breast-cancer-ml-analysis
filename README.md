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
## Detailed Statistical & Visual Analysis Explanation

After cleaning the **Breast Cancer Wisconsin** dataset (`N = 699`: `458` Benign, `241` Malignant) and comparing four machine learning classifiers via **5-Fold Stratified Cross-Validation**, we performed four additional analyses to understand *why* the models perform well, *where* errors occur, and *which* features drive the diagnosis.

### 1. Logistic Regression Odds Ratios (`In [5]`)
- **What we did:** We standardized all nine morphological features using `StandardScaler` so every feature shares the same unit scale (mean = 0, SD = 1). We then fitted a `LogisticRegression` model and plotted the **Odds Ratios** (`exp(coefficient)`) on a logarithmic scale.
- **How to read the plot:**
  - The red dashed vertical line at **`OR = 1`** represents *no effect* on the diagnosis.
  - Bars extending to the right of `1` indicate that a **1-standard-deviation increase** in that feature increases the odds of a tumor being malignant.
  - Standardizing allows a fair, direct comparison of effect sizes across features (e.g., highlighting the strongest predictors such as `Bare_Nuclei` and `Clump_Thickness`).

### 2. 5-Fold Out-of-Fold ROC Curves (`In [6]`, Part 1)
- **What we did:** Using `StratifiedKFold` (5 balanced folds), we generated out-of-fold predicted probabilities for every sample to avoid data leakage, then plotted the **ROC Curve** for all four classifiers on the same axes.
- **How to read the plot:**
  - **X-axis (`False Positive Rate`):** The proportion of benign cases incorrectly flagged as malignant.
  - **Y-axis (`True Positive Rate` / Recall):** The proportion of malignant cases correctly detected.
  - The black dashed diagonal represents random guessing (`AUC = 0.50`). Curves closer to the **top-left corner** indicate stronger discrimination.
  - **Result:** All four models hug the top-left corner, with **Logistic Regression** achieving the highest discriminative ability (`ROC-AUC = 0.9942` in the 5-fold CV summary table).

### 3. Confusion Matrix — Baseline Test Set (`In [6]`, Part 2)
- **What we did:** We displayed the `ConfusionMatrixDisplay` for the 80/20 stratified test split (`140` samples) to inspect exact error types.
- **How to read the four cells:**
  - **True Negative (`89`):** Benign tumors correctly classified as benign.
  - **True Positive (`45`):** Malignant tumors correctly detected as malignant.
  - **False Positive (`3`):** Benign tumors misclassified as malignant (leads to extra follow-up testing, lower clinical risk).
  - **False Negative (`3`):** Malignant tumors missed as benign (the most critical clinical error). Because minimizing false negatives is vital in oncology, the 5-fold CV table highlights **SVM (RBF)** for achieving the highest **Recall (`0.9668`)**.

### 4. Feature Distributions & Mann-Whitney U Test (`In [8]`)
- **What we did:** We selected six key morphological features (`Clump_Thickness`, `Uniformity_of_Cell_Size`, `Uniformity_of_Cell_Shape`, `Bare_Nuclei`, `Bland_Chromatin`, and `Normal_Nucleoli`), plotted **boxplots** comparing Benign vs. Malignant distributions, and ran the two-sided **Mann-Whitney U test** (a non-parametric alternative to the t-test, suitable for ordinal 1–10 scores that are not normally distributed).
- **How to read the plots:**
  - In all six panels, the **Malignant** box (red) sits substantially higher than the **Benign** box (blue), visually explaining why all four classifiers achieved ~96.5% accuracy.
  - The extremely small **`p-values`** displayed above each subplot allow us to reject the null hypothesis and confirm statistically significant differences in feature distributions between benign and malignant tumors.

### Summary
Rather than stopping at accuracy alone, combining **inferential statistics** (`Odds Ratios` and `Mann-Whitney U`) with **cross-validated machine learning evaluation** (`5-Fold CV`, `ROC Curves`, and `Confusion Matrix`) provides both high predictive performance and clear biological interpretability.
