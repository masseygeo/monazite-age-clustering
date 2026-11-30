
from utils import reorder_cluster_labels

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score




def manual_assign_labels(df, intervals, label_col='label'):
    df = df.copy()
    df[label_col] = -1
    for k, (lower, upper) in enumerate(intervals):
        lower = -np.inf if lower is None else lower
        upper = np.inf if upper is None else upper
        mask = (df['age'] >= lower) & (df['age'] < upper)
        df.loc[mask, label_col] = k
    return df



def kmeans_evaluate(df, k, cluster_cols=['age'], random_state=111):
    x = df[cluster_cols].to_numpy()
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(x)
    labels = kmeans.labels_
    inertia = kmeans.inertia_
    if k > 1:
        silhouette = silhouette_score(x, labels)
    else:
        silhouette = np.nan
    return labels, inertia, silhouette



def kmeans_assign_labels(df, k, cluster_cols=['age'], label_col='label', random_state=111):
    df = df.copy()
    labels, _, _ = kmeans_evaluate(df, k, cluster_cols, random_state=random_state)
    df[label_col] = labels
    df = reorder_cluster_labels(df, label_col=label_col)
    return df



def gmm_evaluate(df, k, cluster_cols=['age'], random_state=111):
    x = df[cluster_cols].to_numpy()
    gmm = GaussianMixture(n_components=k, covariance_type='full', n_init=10, init_params='k-means++', random_state=random_state).fit(x)

    ##### component parameters...
    means = gmm.means_.ravel() 
    stds  = np.sqrt(gmm.covariances_.reshape(-1)).ravel()
    weights = gmm.weights_.ravel()

    ##### sample component responsibilities...
    component_responsibilities = gmm.predict_proba(x)
    labels = component_responsibilities.argmax(axis=1)
    assigned_responsibilities = component_responsibilities.max(axis=1)

    ##### model evaluation...
    bic = gmm.bic(x)

    return (labels, assigned_responsibilities), (means, stds, weights), bic



def gmm_assign_labels(df, k, cluster_cols=['age'], random_state=111):
    df = df.copy()
    samples, components, _ = gmm_evaluate(df, k, cluster_cols, random_state=random_state)

    ##### sample assignments...
    labels, responsibilities = samples
    df['label'] = labels
    df['responsibility'] = responsibilities

    ##### component parameters...
    means, stds, weights = components
    df_components = pd.DataFrame({
        'mean': means,
        'std': stds,
        'weight': weights
        })

    ##### chronological relabeling...
    df = reorder_cluster_labels(df, label_col='label')

    return df, df_components



def dbscan_evaluate(df, epsilon, cluster_cols, min_samples):
    x = df[cluster_cols].to_numpy()
    dbs = DBSCAN(eps=epsilon, min_samples=min_samples).fit(x)
    return dbs.labels_



def dbscan_assign_labels(df, epsilon, cluster_cols=['age'], label_col='label', min_samples=5):
    df = df.copy()
    labels = dbscan_evaluate(df, epsilon, cluster_cols, min_samples)
    df[label_col] = labels
    df = reorder_cluster_labels(df, label_col=label_col)
    return df
