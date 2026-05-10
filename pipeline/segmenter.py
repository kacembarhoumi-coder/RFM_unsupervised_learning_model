import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
import hdbscan
import joblib
from pipeline import config

def train_and_save_models(advanced_features):
    print("Training models...")
    # Log transform RFM basics
    rfm_log = pd.DataFrame(index=advanced_features.index)
    rfm_log['recency_log'] = np.log1p(advanced_features['recency'])
    rfm_log['frequency_log'] = np.log1p(advanced_features['frequency'])
    rfm_log['monetary_log'] = np.log1p(advanced_features['monetary'])

    # Get feature cols
    exclude = ['CustomerID']
    feature_cols = [c for c in advanced_features.select_dtypes(include=np.number).columns if c not in exclude]
    
    # We add the log features and exclude the non-logged if we want, but the notebook kept both or just replaced. 
    # The notebook scaled `advanced_features[feature_cols]`.
    
    # Scaler
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(advanced_features[feature_cols])

    # PCA
    pca = PCA(n_components=config.PCA_COMPONENTS, random_state=42)
    x_pca = pca.fit_transform(x_scaled)

    # GMM
    gmm = GaussianMixture(n_components=config.GMM_COMPONENTS, covariance_type='full', n_init=10, max_iter=300, random_state=42)
    gmm.fit(x_pca)

    # HDBSCAN
    hdb = hdbscan.HDBSCAN(min_cluster_size=config.HDBSCAN_MIN_CLUSTER_SIZE, min_samples=config.HDBSCAN_MIN_SAMPLES, metric='euclidean', cluster_selection_method='eom')
    hdb.fit(x_pca)

    # Save artifacts
    print("Saving models...")
    joblib.dump(scaler, config.SCALER_PATH)
    joblib.dump(pca, config.PCA_PATH)
    joblib.dump(gmm, config.GMM_PATH)
    joblib.dump(hdb, config.HDBSCAN_PATH)
    joblib.dump(feature_cols, config.FEATURE_COLS_PATH)
    print("Models saved.")

    # Assign clusters for return
    advanced_features['cluster_gmm'] = gmm.predict(x_pca)
    advanced_features['segment_merged'] = advanced_features['cluster_gmm'].map(config.SEGMENT_MAP)
    return advanced_features

def predict_segments(advanced_features):
    print("Predicting segments for new data...")
    scaler = joblib.load(config.SCALER_PATH)
    pca = joblib.load(config.PCA_PATH)
    gmm = joblib.load(config.GMM_PATH)
    feature_cols = joblib.load(config.FEATURE_COLS_PATH)

    # Ensure all columns exist, if not, create them with 0s
    for c in feature_cols:
        if c not in advanced_features.columns:
            advanced_features[c] = 0

    x_scaled = scaler.transform(advanced_features[feature_cols])
    x_pca = pca.transform(x_scaled)
    clusters = gmm.predict(x_pca)
    
    advanced_features['cluster_gmm'] = clusters
    advanced_features['segment_merged'] = advanced_features['cluster_gmm'].map(config.SEGMENT_MAP)
    return advanced_features
