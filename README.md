# FinGuard-AI: Hybrid Unsupervised Anomaly Detection

This project implements an unsupervised anomaly detection framework for identifying fraudulent financial transactions using a hybrid approach. Financial fraud detection often suffers from extreme class imbalance (with fraud representing < 0.2% of transactions), where supervised models can overfit or struggle with evolving fraud tactics.

To address this, the project utilizes three distinct algorithms whose scores are normalized and fused:
1. **Z-Score Analysis**: Targets univariate monetary deviations (detecting extreme transaction amounts).
2. **K-Means Clustering**: Captures spatial density outliers and broad normative behavioral anomalies.
3. **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**: Effectively isolates low-density transactional bursts and non-linear outliers, utilizing a sampling strategy backed by K-Nearest Neighbors propagation to handle large dataset scaling efficiently.

## Dataset Requirement
The experiment is built to run on the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) dataset.

1. Download the dataset and place `creditcard.csv` in the root directory.
2. The `Class` label is strictly hidden during the algorithmic computations and only revealed at the end for pure evaluation.

## Installation and Setup

1. Clone the repository.
2. Ensure you have Python 3 installed. You can set up a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```
3. Install the required dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib seaborn
   ```

## Execution

Run the main experiment file:
```bash
python main.py
```

## Results and Metrics
The script outputs results directly to the console and saves a visual report consisting of the **ROC Curve**, **Confusion Matrix**, and the **Score Density Distribution** inside the `results/` folder (`results/experiment_results.png`).

### Expected Tradeoffs (Unsupervised)
Because the pipeline operates on purely unsupervised principles:
- **High Recall**: Focuses on catching the most anomalous and distinct patterns.
- **Low Precision**: Generates expected false positives resulting from the severe imbalance inherent to real-world datasets, illustrating standard review-desk operational tradeoffs.

## Files
- `main.py`: The core script that loads data, executes the individual models, fuses scores, and evaluates against hidden labels.
- `results/`: Contains empirical evaluation metrics and visualizations resulting from the script (not tracked in git by default, aside from expected outputs if committed).
