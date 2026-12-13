# Breast Cancer Tumor Classification with kNN

A k-nearest-neighbors model that labels breast tumors as benign or malignant from nine cell measurements. Built in Python for CS 4373 Data Mining at UTSA (Fall 2026).

## What it does
- Loads separate training and test sets and splits the nine features from the class label.
- Fits a baseline kNN model (k = 5).
- Tunes the number of neighbors with 5-fold cross-validation (`GridSearchCV`, k from 3 to 13) and plots mean accuracy for each value.
- Evaluates the tuned model on the held-out test set with a normalized confusion matrix and a classification report.

## Results
| Metric | Value |
| --- | --- |
| Best k | 13 |
| Test accuracy (205 cases) | 96.1% |
| Malignant precision / recall | 0.94 / 0.94 |
| Benign precision / recall | 0.97 / 0.97 |

## Tools
Python, pandas, scikit-learn, matplotlib, Google Colab

## Running it
Open `breast_cancer_knn.ipynb` in Google Colab or Jupyter. The notebook expects `BreastCancer_trn.csv` and `BreastCancer_tst.csv` in a `data/` folder.
