# Car Price Prediction Using Machine Learning

## Project Overview
This project predicts used car selling prices using machine learning regression algorithms. It uses vehicle information such as mileage, fuel type, transmission, engine power, and car age.

## Dataset
- Dataset: Car Details V3
- Original records: 8,128
- Records after removing duplicates: 6,926
- Missing values: Handled using median imputation.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Data Preprocessing
- Removed duplicate records.
- Handled missing values.
- Converted numerical columns.
- Extracted car brand and calculated car age.
- Applied One-Hot Encoding to categorical features.

## Machine Learning Models
1. Linear Regression
2. Random Forest Regressor

## Model Evaluation

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 139761.11 | 71668.89 |
| RMSE | 274241.28 | 122986.81 |
| R² Score | 0.6571 | 0.9310 |

## Conclusion
Random Forest achieved better performance with an R² score of 0.9310. It was selected as the better-performing model for predicting car selling prices.

## Project Structure
- `data/` — Dataset files
- `images/` — Project visualizations
- `car_price_prediction.ipynb` — Complete Jupyter Notebook
- `requirements.txt` — Project dependencies