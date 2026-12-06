# mzansi_dimensionality_reduction.py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

class MzansiDimensionReducer:
    def __init__(self, X_scaled):
        self.X = X_scaled
        
    def extract_principal_components(self, variance_threshold=0.95):
        """Applies PCA and determines components needed for 95% cumulative variance."""
        # 1. Fit PCA without specifying n_components
        pca = PCA()
        pca.fit(self.X)
        
        # 2. Calculate cumulative explained variance ratio
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        
        # 3. Determine the exact number of components needed to cross the threshold
        # np.argmax returns the index of the first True value. We add 1 because 
        # indices are 0-based but component counts are 1-based.
        optimal_n_components = np.argmax(cum_var >= variance_threshold) + 1
        
        return pca, optimal_n_components

    def verify_orthogonality(self, pca_model):
        """Mathematically proves that the extracted eigenvectors are mutually orthogonal."""
        # Extract the components_ matrix (V)
        V = pca_model.components_
        
        # Compute V^T * V (Dot product of the transposed matrix and the original matrix)
        VtV = np.dot(V.T, V)
        
        # Use np.allclose() to check if it approximates the Identity matrix
        # We use a slight tolerance to account for floating-point precision errors
        is_orthogonal = np.allclose(VtV, np.eye(V.shape[0]), atol=1e-5)
        
        return is_orthogonal

    def project_to_manifold(self, n_components=2, n_neighbors=15):
        """Applies UMAP to preserve local and global structures for visualization."""
        # Initialize UMAP reducer
        reducer = umap.UMAP(
            n_components=n_components, 
            n_neighbors=n_neighbors, 
            random_state=42
        )
        
        # Fit and transform the scaled data
        embedding = reducer.fit_transform(self.X)
        
        return embedding

    def generate_scree_data(self, pca_model):
        """Extracts individual explained variance ratios for the Scree plot."""
        # Extract explained_variance_ratio_
        return pca_model.explained_variance_ratio_


def main():
    # 1. Load Dataset
    try:
        df = pd.read_csv('mzansi_customers.csv')
    except FileNotFoundError:
        print("Error: mzansi_customers.csv not found.")
        return

    # 2. Preprocessing (using features from Milestone 1)
    features = [
        'age',
        'income_zar',
        'stokvel_contribution_zar',
        'mobile_money_txns',
        'avg_txn_value_zar',
        'product_holdings'
    ]
    
    # Drop nulls and scale
    df = df.dropna(subset=features).reset_index(drop=True)
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    reducer = MzansiDimensionReducer(X_scaled)

    print("=== 1. PCA & Cumulative Variance ===")
    pca_model, optimal_k = reducer.extract_principal_components(variance_threshold=0.95)
    print(f"Optimal number of components to explain 95% variance: {optimal_k}")

    print("\n=== 2. Scree Plot Data ===")
    ratios = reducer.generate_scree_data(pca_model)
    for i, ratio in enumerate(ratios, 1):
        print(f"  PC{i}: {ratio:.4f} ({ratio*100:.2f}%)")

    print("\n=== 3. Orthogonality Verification ===")
    is_ortho = reducer.verify_orthogonality(pca_model)
    print(f"Are the principal components orthogonal? {is_ortho}")

    print("\n=== 4. UMAP Manifold Projection ===")
    embedding = reducer.project_to_manifold(n_components=2, n_neighbors=15)
    print(f"UMAP embedding shape: {embedding.shape}")
    print(f"First 3 coordinates:\n{np.round(embedding[:3], 4)}")
    
    print("\nDimensionality reduction pipeline executed successfully.")

if __name__ == "__main__":
    main()