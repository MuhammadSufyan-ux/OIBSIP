# SMS Spam Detection

## Project Overview
This project uses Machine Learning to classify SMS messages as Spam or Ham (Legitimate).

## Dataset
SMS Spam Collection Dataset from the UCI Machine Learning Repository.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- WordCloud
- Jupyter Notebook

## Machine Learning Models
1. Multinomial Naive Bayes
2. Support Vector Machine (SVM)

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Naive Bayes | 97.68% | 100% | 81.68% | 89.92% |
| SVM | 97.87% | 96.58% | 86.26% | 91.13% |

## Best Model
SVM achieved the better overall performance based on accuracy, recall, and F1-score.

## How to Run
1. Install dependencies:
   `pip install -r requirements.txt`
2. Open Jupyter Notebook:
   `jupyter notebook`
3. Run `spam_detection.ipynb`.