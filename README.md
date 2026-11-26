# Week 3: Unsupervised Learning & Model Evaluation

This project demonstrates clustering, dimensionality reduction, classification evaluation,
cross-validation, and hyperparameter tuning using the built-in Iris dataset from scikit-learn.

## Learning objectives

- Apply K-Means and Agglomerative (hierarchical) clustering.
- Choose a K-Means cluster count using the elbow method and silhouette score.
- Visualize hierarchical clustering with a dendrogram.
- Apply PCA and inspect explained variance.
- Evaluate a supervised classifier using cross-validation, a confusion matrix,
  precision, recall, F1-score, and ROC-AUC.
- Tune hyperparameters using GridSearchCV.

## Project structure

```text
Week3_ML_Project/
├── README.md
├── requirements.txt
├── week3_project.py
├── REPORT_TEMPLATE.md
├── data/
└── outputs/
```

## Setup

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python week3_project.py
```

The script downloads no external data. It uses `sklearn.datasets.load_iris()`.
It creates plots, CSV files, and a text summary in the `outputs/` folder.

## Important methodological note

Clustering is unsupervised: the algorithms do not use the Iris species labels while
forming clusters. The labels are used only afterward to compare cluster membership
with known species for interpretation.

Confusion matrix, precision, recall, F1-score, and ROC-AUC are supervised
classification metrics. This project therefore evaluates a separate Random Forest
classifier. The classifier is not presented as a clustering algorithm.

The Iris dataset has three classes. ROC-AUC is calculated using a one-vs-rest
multiclass strategy with macro averaging.

## What to submit

1. Upload this project folder to GitHub.
2. Run the script and check the generated `outputs/` files.
3. Review the actual values and write your own observations in `REPORT_TEMPLATE.md`.
4. Include the generated output images and metrics if your evaluator expects evidence.

Do not claim results that you have not generated or inspected. Results may vary slightly
with library versions, although random seeds are fixed in this project.
