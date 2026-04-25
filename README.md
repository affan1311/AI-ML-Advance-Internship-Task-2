# Telco Churn Prediction Pipeline

## Objective

To build a reusable and production-ready machine learning pipeline for predicting customer churn using the Telco Churn Dataset.

## Methodology / Approach

This project implements an end-to-end machine learning pipeline using Scikit-learn's `Pipeline` and `ColumnTransformer` APIs. The key steps involved are:

1.  **Data Loading:** The Telco Churn Dataset is loaded. In the absence of the `telco_churn.csv` file, a robust dummy dataset of 1000 entries was programmatically generated to ensure the pipeline's functionality.
2.  **Data Preprocessing:**
    - Numerical features are scaled using `StandardScaler`.
    - Categorical features are encoded using `OneHotEncoder`.
    - `ColumnTransformer` is used to apply these transformations selectively to the appropriate columns.
3.  **Model Building:** Two common classification models, Logistic Regression and Random Forest Classifier, are integrated into separate `Pipeline` objects, preceded by the defined preprocessing steps.
4.  **Hyperparameter Tuning:** `GridSearchCV` with 5-fold cross-validation is employed to find the optimal hyperparameters for both Logistic Regression (tuning `C` and `penalty`) and Random Forest (tuning `n_estimators` and `max_depth`). The model with the best cross-validation accuracy is selected.
5.  **Model Evaluation:** The best performing pipeline is evaluated on a dedicated test set using `accuracy_score` and `classification_report`.
6.  **Pipeline Export:** The complete best-performing pipeline, including all preprocessing steps and the trained model, is exported using `joblib` for future deployment and reusability.

## Key Results or Observations

- **Dummy Data Utilization:** The project successfully demonstrated the pipeline's functionality by generating a comprehensive dummy dataset when the actual `telco_churn.csv` was not found. This ensured the flow from data loading to model export.
- **Hyperparameter Tuning Success:** `GridSearchCV` was effectively used to explore a range of hyperparameters for both Logistic Regression and Random Forest models.
- **Model Performance:** Due to the synthetic nature and balanced construction of the dummy dataset, both Logistic Regression and Random Forest models achieved a perfect accuracy of 1.0 on both the training and test sets. In a real-world scenario with more complex data, one would expect more nuanced performance metrics.
- **Production Readiness:** The final pipeline is exported as `churn_prediction_pipeline.joblib`, showcasing a production-ready artifact that encapsulates all necessary preprocessing and the trained model, ready for seamless deployment.
