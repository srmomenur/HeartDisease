# Heart Disease Prediction Using Machine Learning
# হৃদরোগ পূর্বাভাস — Machine Learning Project

## 1. Project Overview / প্রজেক্ট পরিচিতি
This project uses the Cleveland heart disease dataset to compare six machine-learning classification models, now enhanced with advanced feature engineering and automated multi-method feature selection.

## 2. What Has Been Done / কী কী করা হয়েছে
- **Data Preprocessing:** Missing-value handling, duplicate removal, scaling, and stratified splitting.
- **Advanced Feature Engineering:**
    - `st_depression_level`
    - `age_cp_interact`
    - `hr_reserve`
    - `rpp`
    - **NEW:** `lipid_imbalance` and `cronotopin_index` added to improve domain-specific predictive power.
- **Robust Feature Selection (New):**
    - Integrated multi-method pipeline including **SelectKBest (ANOVA F-test)**, **Mutual Information**, and **MRMR**.
    - Automated comparison DataFrame for side-by-side evaluation of selected features.
- **Model Evaluation:** Reusable function, Stratified 5-fold CV, and automated metric comparison.

## 3. Feature Selection Methodology / ফিচার সিলেকশন
To ensure model robustness, we utilize three complementary techniques:
1. **SelectKBest (ANOVA F-test):** Identifies features with strong linear relationships with the target.
2. **Mutual Information:** Captures both linear and non-linear dependencies.
3. **MRMR:** Minimizes redundancy between features while maximizing relevance to the target.

*Note: The common features identified across all three methods are prioritized for the final model training.*

## 4. Teacher Permission / Pending Work
- **Categorical Preprocessing:** Currently using existing encoding. One-Hot Encoding evaluation is pending supervisor approval.
- **Hyperparameter Tuning:** Baseline model configurations are used; GridSearchCV/RandomizedSearchCV is planned for the next stage.
- **SHAP Explainability:** Planned for model interpretability.

## 5. How to Run / কীভাবে চালাতে হবে
1. Ensure `Heart_disease_cleveland_new.csv` is in the directory.
2. Run the notebook top to bottom.
3. The pipeline automatically calculates and prints the Top K features for SelectKBest, Mutual Information, and MRMR, and displays a comparison table.
4. Generated graphs are saved in `output_graphs/`.

## 6. Output Graphs / Output Graph
The system automatically generates and saves the following into `output_graphs/`:
- Metric comparisons (Accuracy, Precision, Recall, F1, Specificity, ROC-AUC)
- Combined ROC curves
- Feature importance (Random Forest & XGBoost)
- Confusion Matrices
- Kappa coefficient comparisons
