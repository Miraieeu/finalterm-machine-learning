# Final Term Machine Learning

## Purpose of the Repository
The purpose of this repository is to demonstrate end-to-end machine learning and deep learning pipelines for solving both classification and regression problems. It serves as the final term project submission, showcasing practical skills in data preprocessing, handling class imbalance, hyperparameter tuning, experiment tracking, and model interpretation.

## Brief Overview of the Project
This project is divided into two main tasks, each contained within its own Jupyter Notebook:
1. **Fraud Detection (Classification)**: An end-to-end deep learning workflow designed to detect fraudulent transactions by merging transaction and identity datasets. The notebook focuses on data cleaning, handling high missing values and class imbalance, feature engineering, and building a robust deep learning architecture.
2. **Audio Signal Regression**: A regression task aimed at predicting the release year of music tracks based on their audio signal features (such as timbre, frequency, and pitch). It involves data cleaning, clipping outliers using the Interquartile Range (IQR), robust scaling, and implementing an interpretable deep learning model.

## Description of the Models and Matrix Results Used

### Task 1: Fraud Detection (`uas-01.ipynb`)
- **Models Used**: 
  - **Baseline**: Logistic Regression with balanced class weights.
  - **Final Model**: Multi-Layer Perceptron (MLP) Deep Learning model built with TensorFlow/Keras.
- **Hyperparameter Tuning**: Optuna was utilized to find the optimal architecture (number of units, dropout rate, and learning rate).
- **Experiment Tracking**: MLFlow was used to log parameters, metrics, and models.
- **Evaluation Metrics**: 
  - Primary metric: **ROC-AUC**, which is highly suitable for heavily imbalanced datasets.
  - Secondary metrics: Precision, Recall, F1-Score, Accuracy, and Confusion Matrix.
- **Results Summary**: The baseline Logistic Regression model achieved an ROC-AUC score of ~0.864. The deep learning model was further optimized over multiple trials using Optuna to maximize the validation ROC-AUC.

### Task 2: Regression on Audio Data (`uas-02.ipynb`)
- **Models Used**:
  - Deep Learning Sequential Model (TensorFlow/Keras) with configurable dense layers, dropout, and a single output node for continuous prediction.
- **Hyperparameter Tuning**: Optuna was used to optimize the number of hidden layers (1 to 3), the number of units per layer, and the learning rate.
- **Experiment Tracking**: MLFlow tracked the trials and validation loss.
- **Interpretability**: LIME (Local Interpretable Model-Agnostic Explanations) was implemented to interpret and explain the predictions for individual instances.
- **Evaluation Metrics**: 
  - Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and R-squared ($R^2$).
- **Results Summary**: Optuna tuning successfully found neural network architectures that minimized the loss, achieving a best trial RMSE of approximately 10.51.

## How to Navigate Through the Notebooks
- Start by opening the notebooks in an environment that supports Jupyter (e.g., Kaggle Notebooks, JupyterLab, or VS Code).
- **`uas-01.ipynb`**: Contains the complete pipeline for the classification task. You can follow the sections chronologically from dataset merging, simple feature engineering, preprocessing, baseline modeling, to training and evaluating the Optuna-tuned deep learning model.
- **`uas-02.ipynb`**: Contains the regression pipeline. Follow the steps from handling missing values and clipping outliers, splitting and scaling the data with RobustScaler, running the MLFlow/Optuna tracking, to finally displaying the LIME explanations.
- MLFlow tracking UI can be launched locally via the terminal to view all logged metrics and experiments.

## Identification
- **Nama** : Faris Aryaputra
- **NIM** : 101032300067
- **Kelas**: TK-47-GAB0102