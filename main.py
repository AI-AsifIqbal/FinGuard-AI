import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath):
    print(f"Loading '{filepath}'...")
    df = pd.read_csv(filepath)
    y = df['Class'].values
    X_df = df.drop(columns=['Class', 'Time'], errors='ignore')
    
    if 'Amount' in X_df.columns:
        scaler = StandardScaler()
        X_df['Amount'] = scaler.fit_transform(X_df[['Amount']])
    return X_df, y

def z_score_anomaly(X_df):
    print("Computing Z-Score anomalies on Amount...")
    amount = X_df['Amount'].values
    return np.abs(amount) # Since it's StandardScaled, mean is ~0, std is ~1

def kmeans_anomaly(X_df, k=5):
    print(f"Computing K-Means (k={k}) anomalies...")
    t0 = time.time()
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_df)
    distances = kmeans.transform(X_df)
    print(f"K-Means finished in {time.time() - t0:.2f} seconds.")
    return np.min(distances, axis=1)

def dbscan_anomaly(X_df, eps=4.5, min_samples=10, sample_size=50000):
    print(f"Computing DBSCAN anomalies (approximated via sampling)...")
    t0 = time.time()
    
    # Randomly sample the dataset to make DBSCAN computationally feasible
    np.random.seed(42)
    n_samples = len(X_df)
    sample_size = min(sample_size, n_samples)
    indices = np.random.choice(n_samples, sample_size, replace=False)
    X_sample = X_df.iloc[indices]
    
    # Fit DBSCAN on the sample
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    dbscan.fit(X_sample)
    
    # Identify core samples from the DBSCAN fit
    core_samples_mask = np.zeros_like(dbscan.labels_, dtype=bool)
    core_samples_mask[dbscan.core_sample_indices_] = True
    core_samples = X_sample.iloc[core_samples_mask]
    
    print(f"DBSCAN fitted on {sample_size} samples. Found {len(core_samples)} core points.")
    
    # Use NearestNeighbors to classify all points based on distance to core samples
    # If a point is within 'eps' distance of a core sample, it's an inlier (0)
    # Otherwise, it's an outlier/anomaly (1)
    if len(core_samples) > 0:
        nn = NearestNeighbors(n_neighbors=1, algorithm='kd_tree', n_jobs=-1)
        nn.fit(core_samples)
        distances, _ = nn.kneighbors(X_df)
        labels = (distances.flatten() > eps).astype(float)
    else:
        # If no core samples were found, everything is an outlier
        labels = np.ones(n_samples)
        
    print(f"DBSCAN propagation finished in {time.time() - t0:.2f} seconds.")
    return labels

def normalize(scores):
    return MinMaxScaler().fit_transform(scores.reshape(-1, 1)).flatten()

def evaluate_and_visualize(y_true, scores, threshold_percentile=99.0):
    print("Evaluating results...")
    roc_auc = roc_auc_score(y_true, scores)
    
    threshold_value = np.percentile(scores, threshold_percentile)
    y_pred = (scores >= threshold_value).astype(int)
    
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print("-" * 30)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Threshold Percentile: {threshold_percentile}%")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("-" * 30)
    
    cm = confusion_matrix(y_true, y_pred)
    
    print("Saving visualizations...")
    os.makedirs('results', exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
    axes[0].plot([0, 1], [0, 1], color='navy', linestyle='--')
    axes[0].set_title('ROC Curve')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend(loc="lower right")
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('Confusion Matrix')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')
    
    # Score Distribution
    axes[2].hist(scores[y_true == 0], bins=50, alpha=0.5, color='blue', label='Normal', density=True)
    axes[2].hist(scores[y_true == 1], bins=50, alpha=0.5, color='red', label='Fraud', density=True)
    axes[2].set_title('Score Distribution')
    axes[2].set_xlabel('Composite Anomaly Score')
    axes[2].set_ylabel('Density')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('results/experiment_results.png')
    print("Saved 'results/experiment_results.png'.")

def main():
    filepath = 'creditcard.csv'
    if not os.path.exists(filepath):
        print(f"Dataset not found: {filepath}\nPlease place creditcard.csv in the same directory.")
        return
        
    X_df, y = load_data(filepath)
    
    z_scores = z_score_anomaly(X_df)
    k_scores = kmeans_anomaly(X_df, k=5)
    
    # We use approximation to circumvent O(N^2) memory/time blowout
    d_scores = dbscan_anomaly(X_df, eps=4.5, min_samples=10, sample_size=50000)
    
    print("Normalizing and fusing scores...")
    z_norm = normalize(z_scores)
    k_norm = normalize(k_scores)
    d_norm = d_scores # already 0 or 1
    
    w_z, w_k, w_d = 0.2, 0.4, 0.4
    final_scores = (w_z * z_norm + w_k * k_norm + w_d * d_norm) / (w_z + w_k + w_d)
    
    evaluate_and_visualize(y, final_scores, threshold_percentile=99.0)

if __name__ == '__main__':
    main()
