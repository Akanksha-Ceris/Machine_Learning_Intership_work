"""
Week 3: Unsupervised Learning & Model Evaluation

Run:
    python week3_project.py

Outputs are saved in the ./outputs directory.
Dataset: built-in Iris dataset from scikit-learn (no external download).
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")  # Allows saving figures in headless environments.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def save_clustering_results(X_scaled, y, feature_names):
    """Run K-Means and hierarchical clustering without using species labels."""
    inertias = []
    silhouette_rows = []

    # Explore cluster counts from 2 through 6.
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_scaled)
        inertias.append({"k": k, "inertia": model.inertia_})
        silhouette_rows.append({
            "k": k,
            "silhouette_score": silhouette_score(X_scaled, labels)
        })

    pd.DataFrame(inertias).to_csv(OUTPUT_DIR / "elbow_inertia.csv", index=False)
    silhouette_df = pd.DataFrame(silhouette_rows)
    silhouette_df.to_csv(OUTPUT_DIR / "silhouette_scores.csv", index=False)

    # Select k=3 for a transparent comparison with the three known Iris species.
    # Labels are not passed to K-Means.
    kmeans = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)

    # Elbow plot
    plt.figure(figsize=(7, 5))
    plt.plot([r["k"] for r in inertias], [r["inertia"] for r in inertias], marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_method.png", dpi=160)
    plt.close()

    # Silhouette plot
    plt.figure(figsize=(7, 5))
    plt.plot(
        silhouette_df["k"],
        silhouette_df["silhouette_score"],
        marker="o",
    )
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette Score by Cluster Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "silhouette_scores.png", dpi=160)
    plt.close()

    # PCA projection for 2D visualization
    pca_2d = PCA(n_components=2)
    X_2d = pca_2d.fit_transform(X_scaled)

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(
        X_2d[:, 0], X_2d[:, 1], c=kmeans_labels, cmap="viridis", s=45
    )
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("K-Means Clusters Visualized with PCA")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "kmeans_clusters.png", dpi=160)
    plt.close()

    # Hierarchical clustering using Ward linkage
    Z = linkage(X_scaled, method="ward")
    plt.figure(figsize=(12, 6))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=45, leaf_font_size=9)
    plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)")
    plt.xlabel("Cluster or observation")
    plt.ylabel("Ward distance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hierarchical_dendrogram.png", dpi=160)
    plt.close()

    hierarchical = AgglomerativeClustering(n_clusters=3, linkage="ward")
    hierarchical_labels = hierarchical.fit_predict(X_scaled)

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(
        X_2d[:, 0], X_2d[:, 1], c=hierarchical_labels, cmap="plasma", s=45
    )
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Hierarchical Clusters Visualized with PCA")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hierarchical_clusters.png", dpi=160)
    plt.close()

    # Save cluster assignments. Species is included only for post-hoc interpretation.
    result_df = pd.DataFrame({
        "true_species_label_for_interpretation_only": y,
        "kmeans_cluster": kmeans_labels,
        "hierarchical_cluster": hierarchical_labels,
    })
    result_df.to_csv(OUTPUT_DIR / "cluster_assignments.csv", index=False)

    return pca_2d, X_2d


def run_pca(X_scaled, feature_names):
    """Fit PCA and save explained-variance information and visualization."""
    pca = PCA()
    pca.fit(X_scaled)

    variance_df = pd.DataFrame({
        "principal_component": [
            f"PC{i}" for i in range(1, len(pca.explained_variance_ratio_) + 1)
        ],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    variance_df.to_csv(OUTPUT_DIR / "pca_explained_variance.csv", index=False)

    plt.figure(figsize=(7, 5))
    components = np.arange(1, len(pca.explained_variance_ratio_) + 1)
    plt.bar(components, pca.explained_variance_ratio_, alpha=0.8, label="Individual")
    plt.plot(
        components,
        np.cumsum(pca.explained_variance_ratio_),
        marker="o",
        label="Cumulative",
    )
    plt.xticks(components)
    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.title("PCA Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pca_variance.png", dpi=160)
    plt.close()

    # Two-component projection, colored by known species for visualization only.
    X_2d = PCA(n_components=2).fit_transform(X_scaled)
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=iris_target_global, cmap="viridis", s=45)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("Iris Dataset Projected onto First Two Principal Components")
    plt.colorbar(scatter, label="Species class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pca_visualization.png", dpi=160)
    plt.close()

    return variance_df


def run_classification_evaluation(X, y, target_names):
    """Evaluate a separate supervised Random Forest classification model."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Scaling is inside the pipeline so each CV fold learns scaling from its
    # training partition only. Random Forest does not require scaling, but this
    # pipeline keeps preprocessing explicit and demonstrates leakage-safe practice.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring="accuracy"
    )

    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 3, 5],
        "classifier__min_samples_split": [2, 4],
    }
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    # Multiclass ROC-AUC, one-vs-rest, macro average.
    y_test_binary = label_binarize(y_test, classes=np.arange(len(target_names)))
    macro_auc = roc_auc_score(
        y_test, y_prob, labels=np.arange(len(target_names)),
        multi_class="ovr", average="macro"
    )

    # Confusion matrix plot
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    # One-vs-rest ROC curves for each class
    plt.figure(figsize=(7, 5))
    for class_index, class_name in enumerate(target_names):
        fpr, tpr, _ = roc_curve(y_test_binary[:, class_index], y_prob[:, class_index])
        class_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC = {class_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multiclass ROC Curves (One-vs-Rest)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
    plt.close()

    metrics_text = f"""SUPERVISED CLASSIFICATION EVALUATION
Dataset: Iris
Model: Random Forest in a scikit-learn Pipeline
Train/test split: 75% / 25%, stratified
Random state: {RANDOM_STATE}

Test accuracy: {accuracy_score(y_test, y_pred):.4f}
5-fold CV accuracy scores: {np.array2string(cv_scores, precision=4)}
5-fold CV mean accuracy: {cv_scores.mean():.4f}
5-fold CV standard deviation: {cv_scores.std():.4f}

Best GridSearchCV parameters:
{search.best_params_}
Best GridSearchCV mean CV accuracy: {search.best_score_:.4f}

Macro ROC-AUC (one-vs-rest): {macro_auc:.4f}

Confusion matrix (rows=true, columns=predicted):
{cm}

Classification report:
{report}

Interpretation reminder:
- Precision: among items predicted as a class, the proportion that were correct.
- Recall: among actual items in a class, the proportion correctly identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: measures ranking discrimination; multiclass result uses one-vs-rest macro averaging.
"""
    (OUTPUT_DIR / "classification_metrics.txt").write_text(
        metrics_text, encoding="utf-8"
    )

    return metrics_text


def main():
    global iris_target_global

    iris = load_iris()
    X = iris.data
    y = iris.target
    iris_target_global = y
    feature_names = iris.feature_names
    target_names = list(iris.target_names)

    # Save a copy of the dataset for transparency and reproducibility.
    dataset_df = pd.DataFrame(X, columns=feature_names)
    dataset_df["species"] = [target_names[i] for i in y]
    dataset_df.to_csv(OUTPUT_DIR / "iris_dataset_used.csv", index=False)

    # Scaling for distance-based clustering and PCA.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Dataset shape:", X.shape)
    print("Features:", feature_names)
    print("Classes:", target_names)

    pca_variance = run_pca(X_scaled, feature_names)
    save_clustering_results(X_scaled, y, feature_names)
    metrics_text = run_classification_evaluation(X, y, target_names)

    print("\\nPCA explained variance:")
    print(pca_variance.to_string(index=False))
    print("\\n" + metrics_text)
    print(f"All plots and result files have been saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
