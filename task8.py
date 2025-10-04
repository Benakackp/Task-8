import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Step 1: Create artifacts folder if it doesn't exist
os.makedirs("artifacts", exist_ok=True)

# Step 2: Load dataset
data = pd.read_csv("Mall_Customers.csv")
print("Dataset Loaded Successfully!")
print("First 5 rows:\n", data.head())

# Step 3: Select features for clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Step 4: Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: Find optimal number of clusters (Elbow Method)
inertia = []
K = range(1, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, inertia, marker='o')
plt.title('Elbow Method - Optimal k')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.grid(True)
plt.tight_layout()
plt.savefig("artifacts/elbow_plot.png")
print(" Elbow plot saved to artifacts/elbow_plot.png")

# Step 6: Apply K-Means with optimal K (say 5)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
labels = kmeans.fit_predict(X_scaled)
data['Cluster'] = labels

# Step 7: Visualize clusters
plt.figure(figsize=(8,6))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='tab10',
    data=data,
    s=80
)
plt.title('Customer Segments using K-Means')
plt.tight_layout()
plt.savefig("artifacts/cluster_plot.png")
print(" Cluster plot saved to artifacts/cluster_plot.png")

# Step 8: Evaluate clustering
sil_score = silhouette_score(X_scaled, labels)
print(f" Silhouette Score: {sil_score:.3f}")

# Step 9: Save results
output_path = "artifacts/Clustered_Customers.csv"
data.to_csv(output_path, index=False)
print(f" Clustered data saved to {output_path}")

print("\nAll outputs are stored in the 'artifacts' folder.")