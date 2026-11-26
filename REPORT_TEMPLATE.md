# Week 3 Final Report: Unsupervised Learning & Model Evaluation

**Name:** [Your name]  
**Course/Internship:** [Program name]  
**Date:** [Submission date]  
**GitHub repository:** [Paste your repository URL]

## 1. Aim

The aim of this project is to explore unsupervised learning using K-Means and
hierarchical clustering, apply PCA for dimensionality reduction, and demonstrate
supervised model evaluation and hyperparameter tuning.

## 2. Dataset

This project uses the Iris dataset supplied by scikit-learn. It contains 150
observations, four numeric measurements, and three species. The species labels are
not used to train the clustering algorithms.

Describe the dataset shape, features, and any preprocessing after running the script.

## 3. Preprocessing

Explain why feature scaling is important for distance-based algorithms. This project
uses `StandardScaler` before clustering and PCA. The classifier is evaluated in a
pipeline so scaling is fitted only on the training folds, reducing data leakage.

## 4. K-Means clustering

Explain that K-Means assigns observations to the nearest centroid and repeatedly
updates centroids to reduce within-cluster squared distances.

Discuss:
- The elbow plot (`outputs/elbow_method.png`).
- The silhouette scores (`outputs/silhouette_scores.csv`).
- The selected number of clusters and why it was selected.
- The cluster plot (`outputs/kmeans_clusters.png`).

Insert actual observations from your generated results here.

## 5. Hierarchical clustering

Explain agglomerative clustering: each observation starts as its own cluster and
clusters are merged according to a linkage rule. This project uses Ward linkage.

Discuss the dendrogram (`outputs/hierarchical_dendrogram.png`) and compare the
cluster assignments with K-Means (`outputs/hierarchical_clusters.png`).

## 6. PCA dimensionality reduction

Explain that PCA transforms correlated features into orthogonal components that
capture as much variance as possible.

Report the explained variance ratios and cumulative variance printed by the script.
Discuss `outputs/pca_variance.png` and `outputs/pca_visualization.png`.

## 7. Supervised model evaluation

A Random Forest classifier is evaluated separately from clustering. The dataset is
split into training and test sets with stratification.

Report the test accuracy, confusion matrix, per-class precision/recall/F1, and
macro ROC-AUC from `outputs/classification_metrics.txt`. Discuss the confusion
matrix and ROC curve (`outputs/roc_curve.png`).

## 8. Cross-validation

Describe stratified 5-fold cross-validation and report the mean and standard
deviation of the accuracy scores from `outputs/classification_metrics.txt`.

Explain why cross-validation provides a more reliable estimate than relying on one
train/test split alone.

## 9. Hyperparameter tuning

Describe GridSearchCV and the parameter grid used for the Random Forest. Report the
best parameters and best cross-validation score printed in the metrics file.

## 10. Conclusion

Summarize what you learned about:
- The strengths and limitations of K-Means and hierarchical clustering.
- The usefulness and information loss trade-off of PCA.
- Why classification evaluation metrics and cross-validation matter.
- What the hyperparameter search showed.

## 11. Limitations

Mention that Iris is a small, clean teaching dataset. Results on larger, noisier,
imbalanced, or real-world datasets may be different. Clusters do not necessarily
correspond exactly to known species.
