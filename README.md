Anomaly-Aware Sequential Pattern Mining for Event Logs

Overview

This project analyzes event log data to discover frequent behavioral patterns and detect anomalous process executions using PrefixSpan, K-Means clustering, and Isolation Forest.

Objectives

- Extract frequent event sequences
- Group similar traces
- Detect anomalies
- Provide insights through visualization
  
Techniques Used

PrefixSpan (pattern mining), K-Means / MiniBatchKMeans (clustering), Isolation Forest (anomaly detection), PCA (visualization)

Workflow

1. Data Loading
2. Preprocessing
3. Trace Construction
4. Pattern Mining
5. Feature Matrix
6. Clustering
7. Anomaly Detection
8. Visualization
9. Experimental Analysis

Dataset

BPI Challenge 2017 event log dataset

How to Run

Install dependencies: pandas, numpy, matplotlib, seaborn, scikit-learn, prefixspan
Run: python pipeline.py

Performance Optimizations

Reduced dataset size, used MiniBatchKMeans, limited cluster search, reused feature matrix

Limitations

Computational cost of PrefixSpan, parameter sensitivity, PCA information loss

Future Work
Deep learning models, real-time detection, dashboard integration, distributed processing
