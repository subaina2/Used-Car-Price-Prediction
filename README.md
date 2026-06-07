# Used-Car-Price-Prediction
Developed an end to end machine learning pipeline for used car price prediction using Linear Regression, Random Forest, and XGBoost. Performed data preprocessing, feature engineering, classification, and clustering, then deployed the best-performing XGBoost model through an interactive Streamlit web application.


## Features

* Data cleaning and preprocessing
* Feature engineering (car age, horsepower, engine size)
* Price prediction using Linear Regression, Random Forest, and XGBoost
* Vehicle price segment classification (Budget, Mid-Range, Premium)
* Market segmentation using K-Means clustering
* Model serialization for deployment

## Results

* XGBoost achieved the best performance with:

  * R² Score: 0.8433
  * MAE: $5,612.76
  * RMSE: $8,288.66
* Random Forest Classifier achieved 82% accuracy for price-segment classification.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib
