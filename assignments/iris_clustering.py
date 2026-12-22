"""
Week 3 - Iris Flower Clustering Project
Tasks:
1. Apply K-Means (k=3) and print cluster centers.
2. Visualize clusters using Matplotlib.
3. Apply PCA to reduce the dataset to 2D.
4. Print the explained variance ratio.
5. Compare predicted clusters with true Iris labels.
6. Use the Elbow method and save/load the model with joblib.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
OUTPUTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def main():
    iris = load_iris()
    X = iris.data
    y_true = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    # Scale features before distance-based clustering and PCA.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-Means clustering with k=3.
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    print("\n=== WEEK 3: IRIS FLOWER CLUSTERING ===")
    print(f"Dataset shape: {X.shape}")
    print("\nCluster centers (standardized feature scale):")
    print(kmeans.cluster_centers_)
    print("\nNumber of samples in each predicted cluster:")
    for cluster_id, count in enumerate(np.bincount(clusters)):
        print(f"Cluster {cluster_id}: {count}")

    # PCA to two dimensions.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    print("\nPCA explained variance ratio:")
    print(pca.explained_variance_ratio_)
    print(f"Total variance explained by 2 components: {pca.explained_variance_ratio_.sum():.4f}")

    # Scatter plot of K-Means clusters in PCA space.
    plt.figure(figsize=(8, 6))
    for cluster_id in range(3):
        mask = clusters == cluster_id
        plt.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=f"Predicted cluster {cluster_id}", alpha=0.75
        )
    plt.title("Iris K-Means Clusters (PCA 2D)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS / "iris_kmeans_clusters_pca.png", dpi=300)
    plt.close()

    # Compare clusters with true labels. Cluster IDs are arbitrary, so this
    # matrix is a descriptive comparison, not a classification accuracy score.
    matrix = confusion_matrix(y_true, clusters)
    print("\nTrue-label vs predicted-cluster count matrix")
    print("(Rows: true Iris class; columns: K-Means cluster)")
    print(matrix)
    print("\nTrue label names:", list(target_names))

    # Visualize true labels in the same PCA projection.
    plt.figure(figsize=(8, 6))
    for class_id, class_name in enumerate(target_names):
        mask = y_true == class_id
        plt.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=f"True: {class_name}", alpha=0.75
        )
    plt.title("True Iris Labels (PCA 2D)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS / "iris_true_labels_pca.png", dpi=300)
    plt.close()

    # Elbow method: compare within-cluster sum of squares for several K values.
    k_values = range(1, 11)
    inertias = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        inertias.append(model.inertia_)

    plt.figure(figsize=(8, 6))
    plt.plot(list(k_values), inertias, marker="o")
    plt.title("Elbow Method for Choosing K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia (within-cluster sum of squares)")
    plt.xticks(list(k_values))
    plt.tight_layout()
    plt.savefig(OUTPUTS / "iris_elbow_method.png", dpi=300)
    plt.close()

    # Save and reload the fitted K-Means model and scaler.
    model_path = MODELS / "iris_kmeans_model.joblib"
    joblib.dump({"model": kmeans, "scaler": scaler}, model_path)
    saved_objects = joblib.load(model_path)
    reloaded_clusters = saved_objects["model"].predict(
        saved_objects["scaler"].transform(X)
    )
    print(f"\nModel saved to: {model_path}")
    print("Model reload check:", "successful" if np.array_equal(clusters, reloaded_clusters) else "failed")
    print(f"\nGraphs saved in: {OUTPUTS}")
    print("Project completed successfully.")


if __name__ == "__main__":
    main()
