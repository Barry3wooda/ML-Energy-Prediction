# Appliances Energy Prediction
## Nonlinear Regression with Ensemble Methods
### Machine Learning Final Project — University of Messina

---

## Project Overview

This project develops a complete supervised machine learning pipeline
to predict the energy consumption of appliances in a low-energy house
in Belgium. The dataset contains 19,735 observations collected at
10-minute intervals over 4.5 months, with features including indoor
temperature and humidity from 9 rooms, outdoor weather conditions,
and time-derived variables.

Target variable: Appliances — energy consumed in Wh per 10 minutes
Problem type:   Regression
Best model:     Random Forest (R²=0.610, MAE=29.22 Wh)

---

## Dataset

Title:   Appliances Energy Prediction
Source:  UCI Machine Learning Repository
Link:    https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
Reference: Candanedo, L. M., Feldmann, A., & Degemmis, D. (2017).
           Data driven prediction models of energy use of appliances
           in a low-energy house. Energy and Buildings, 145, 13-25.
           https://doi.org/10.1016/j.enbuild.2017.03.040

Size:    19,735 rows, 29 columns
Target:  Appliances (energy in Wh per 10 minutes)

Note: Dataset not included in this repository due to file size.
      Download from the UCI link above and place in project folder.

---

## Project Structure

ml-energy-prediction/
├── final_project.ipynb       ← main notebook (code + analysis)
├── ML_Project_Report.pdf     ← 3-4 page written report
└── README.md                 ← this file

---

## Pipeline

1. Exploratory Data Analysis (EDA)
   - Dataset description and statistics
   - Target variable distribution (histogram, boxplot)
   - Energy consumption over time (time series)
   - Correlation heatmap
   - Scatter plots of key features vs energy

2. Data Preprocessing
   - Feature engineering: extracted hour and weekday from date
   - Dropped random noise columns rv1 and rv2
   - Outlier detection using IQR method
     (2,138 outliers detected, kept as real events)
   - Feature scaling using StandardScaler

3. Train-Test Split
   - 80/20 split (15,788 train / 3,947 test)
   - random_state=42 for reproducibility

4. Model Development
   - Linear Regression (baseline)
   - Decision Tree Regressor
   - Polynomial Regression with Ridge regularization
   - Random Forest Regressor
   - KNN Regressor (additional baseline)
   - Hyperparameter tuning with GridSearchCV (cv=5)

5. Model Evaluation
   - Metrics: MAE, RMSE, R²
   - Train and test comparison
   - Predicted vs actual plots
   - Residual analysis

6. Interpretation
   - Feature importance (Random Forest)
   - Linear regression coefficients
   - Error analysis and failure cases

7. Dimensionality Reduction
   - PCA: 27 features reduced to 12 components (95% variance)
   - Performance comparison: original vs PCA features

8. Feature Selection
   - Tested top 5, 10, 15, and all 27 features
   - Top 15 features achieved best performance (R²=0.616)

---

## Results

Model                    | MAE Test | RMSE Test | R² Test
-------------------------|----------|-----------|--------
Linear Regression        | 52.59    | 91.13     | 0.170
Decision Tree            | 50.01    | 90.60     | 0.180
KNN (K=3)               | 31.40    | 70.51     | 0.503
Polynomial + Ridge       | 41.72    | 73.92     | 0.454
Random Forest (All 27)   | 29.22    | 62.48     | 0.610
Random Forest + PCA      | 33.92    | 70.25     | 0.507
Random Forest (Top 10)   | 29.71    | 69.54     | 0.599
Random Forest (Top 15)   | 28.78    | 62.11     | 0.616 ✅

Best model: Random Forest with Top 15 features
R²=0.616, MAE=28.78 Wh

---

## Key Findings

1. Energy consumption is a nonlinear problem
   Linear regression (R²=0.170) vs Random Forest (R²=0.616)
   confirms that ensemble methods are essential

2. Hour of day is the most important predictor (importance=0.080)
   Energy follows strong daily human routines

3. Humidity features dominate the top 10 most important features
   They act as proxies for human activity (cooking, laundry)

4. Feature selection outperforms dimensionality reduction
   Top 15 features (R²=0.616) beats PCA (R²=0.507)
   and even all 27 features (R²=0.607)

5. Model struggles with high energy spikes (>400 Wh)
   Median error = 10.8 Wh (excellent for normal consumption)
   but errors reach 430-540 Wh on extreme spikes

---

## Requirements

Install required libraries:
pip3 install pandas numpy matplotlib seaborn scikit-learn

Python version: 3.11+

---

## How to Run

1. Download dataset from UCI repository (link above)
2. Place energydata_complete.csv in the project folder
3. Open final_project.ipynb in VS Code or Jupyter
4. Run all cells from top to bottom

---
