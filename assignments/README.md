# Week 3 – Iris Flower Clustering Project

## Overview
This project demonstrates unsupervised machine learning using the Iris dataset.

## Tasks covered
- K-Means clustering with `k=3`
- Printing cluster centers
- Visualizing predicted clusters with Matplotlib
- PCA dimensionality reduction to 2D
- Printing the explained variance ratio
- Comparing predicted clusters with the true Iris labels
- Elbow method for choosing K
- Saving and loading the trained model using joblib

## Project structure
```text
week3_iris_flower_clustering/
├── assignments/
│   └── iris_clustering.py
├── models/
│   └── iris_kmeans_model.joblib   # created after running the script
├── outputs/
│   ├── iris_kmeans_clusters_pca.png
│   ├── iris_true_labels_pca.png
│   └── iris_elbow_method.png
├── README.md
└── requirements.txt
```

## Setup
Open this folder in VS Code. In the terminal, run:

```powershell
python -m pip install -r requirements.txt
```

## Run the project
```powershell
python assignments/iris_clustering.py
```

The script uses the Iris dataset included with scikit-learn, so no separate CSV download is required. It creates the graphs in `outputs/` and saves the model in `models/`.

## Note about cluster comparison
K-Means cluster numbers are arbitrary. For example, cluster 0 does not automatically mean Setosa. The printed matrix compares true class rows with predicted cluster columns; it should not be interpreted directly as a classification accuracy score.
