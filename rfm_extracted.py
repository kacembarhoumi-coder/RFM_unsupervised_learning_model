import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns
from datetime import datetime
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)
%matplotlib inline

data = pd.read_excel("Online Retail.xlsx", dtype={"CustomerID": str})

data.info()

print(data.isnull().sum())
print(data.describe())


print(data.duplicated().sum())

print(f"cancelled puchases are: {len(data[data['InvoiceNo'].astype(str).str.startswith('C')])}")
print(f"purchases with negative quantity are:  {(data['Quantity']<0).sum():,}")
print(f"zero or negative unit prices :  {(data['UnitPrice']<=0).sum()}")


valid_customers = data['CustomerID'].dropna().nunique()

fig, axes = plt.subplots(1,2, figsize=(12,4))
data['Quantity'].clip(0, 200).hist(bins=50, ax=axes[0], color='#7F77DD')
axes[0].set_title('Quantity distribution (clipped at 200)')

data['UnitPrice'].clip(0, 50).hist(bins=50, ax=axes[1], color='#1D9E75')
axes[1].set_title('UnitPrice distribution (clipped at 50)')

plt.tight_layout()
plt.show()

df = data.copy()

df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[df['Quantity']>0]
df =df[df['UnitPrice']>0]


df['TotalPrice'] = df['Quantity']*df['UnitPrice']

reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

print("=== Clean dataset summary ===")
print(f"Rows        : {len(df):,}")
print(f"Customers   : {df['CustomerID'].nunique():,}")
print(f"Date range  : {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
print(f"Revenue range: £{df['TotalPrice'].min():.2f} → £{df['TotalPrice'].max():,.2f}")

# No nulls should remain in key columns
assert df[['CustomerID', 'InvoiceDate', 'Quantity', 'UnitPrice', 'TotalPrice']].isnull().sum().sum() == 0
print("\nNo nulls in key columns ✓")

snapshot_date = reference_date  # the date we defined in step 2

rfm = df.groupby('CustomerID').agg(
    recency   = ('InvoiceDate',  lambda x: (snapshot_date - x.max()).days),
    frequency = ('InvoiceNo',    'nunique'),   # unique invoices, not line items
    monetary  = ('TotalPrice',   'sum')
).reset_index()

print(rfm.shape)
rfm.head(10)

print(rfm[['recency', 'frequency', 'monetary']].describe())

# Cell 12 — Plot raw distributions

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
cols = ['recency', 'frequency', 'monetary']
colors = ['#7F77DD', '#1D9E75', '#D85A30']

for ax, col, color in zip(axes, cols, colors):
    rfm[col].hist(bins=50, ax=ax, color=color, edgecolor='none')
    ax.set_title(f'{col} (raw)')
    ax.set_xlabel(col)

plt.tight_layout()
plt.show()

# Cell 13 — Log transform

# log1p = log(x + 1), handles zero values safely
rfm['recency_log']   = np.log1p(rfm['recency'])
rfm['frequency_log'] = np.log1p(rfm['frequency'])
rfm['monetary_log']  = np.log1p(rfm['monetary'])

# Compare before and after
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

for i, col in enumerate(['recency', 'frequency', 'monetary']):
    rfm[col].hist(bins=50, ax=axes[0][i], color='#B4B2A9', edgecolor='none')
    axes[0][i].set_title(f'{col} — raw')

    rfm[f'{col}_log'].hist(bins=50, ax=axes[1][i], color='#7F77DD', edgecolor='none')
    axes[1][i].set_title(f'{col} — after log1p')

plt.tight_layout()
plt.show()

scaler = StandardScaler()
features = ['recency_log','frequency_log','monetary_log']
rfm_scaled = scaler.fit_transform(rfm[features])
rfm_scaled = pd.DataFrame(rfm_scaled, columns=features, index=rfm.index)
print(rfm_scaled.describe())

from sklearn.cluster import KMeans
inertias = []
K_range = range(2,11)
for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(rfm_scaled)
    inertias.append(km.inertia_)



plt.figure(figsize=(8, 4))
plt.plot(K_range, inertias, marker='o', color='#7F77DD', linewidth=2)
plt.xlabel('Number of clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow method')
plt.xticks(K_range)
plt.tight_layout()
plt.show()

from sklearn.metrics import silhouette_score

silouhette_scores = []
for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = km.fit_predict(rfm_scaled)
    score = silhouette_score(rfm_scaled, labels, sample_size=5000,random_state=42)
    silouhette_scores.append(score)
    print(f"K={k}  silhouette={score:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(K_range, silouhette_scores, marker='o', color='#1D9E75', linewidth=2)
plt.xlabel('Number of clusters (K)')
plt.ylabel('Silhouette score')
plt.title('Silhouette score by K')
plt.xticks(K_range)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(K_range, inertias, marker='o', color='#7F77DD', linewidth=2)
axes[0].set_title('Elbow — inertia')
axes[0].set_xlabel('K')
axes[0].set_ylabel('Inertia')
axes[0].set_xticks(K_range)

axes[1].plot(K_range, silouhette_scores, marker='o', color='#1D9E75', linewidth=2)
axes[1].set_title('Silhouette score')
axes[1].set_xlabel('K')
axes[1].set_ylabel('Score')
axes[1].set_xticks(K_range)

plt.tight_layout()
plt.show()

best_k = K_range[silouhette_scores.index(max(silouhette_scores))]
print(f"Best K by silhouette: {best_k}")



km = KMeans(
    n_clusters=6,
    init='k-means++',   # smarter initialization than random
    n_init=10,          # run 10 times with different seeds, keep best
    random_state=42
)

rfm['cluster'] = km.fit_predict(rfm_scaled)

print(rfm['cluster'].value_counts().sort_index())

profile = rfm.groupby('cluster').agg(
    n_customers = ('CustomerID', 'count'),
    recency_mean     = ('recency',   'mean'),
    frequency_mean   = ('frequency', 'mean'),
    monetary_mean    = ('monetary',  'mean'),
    monetary_median  = ('monetary',  'median'),
    monetary_total   = ('monetary',  'sum')
).round(1)

profile['pct_customers'] = (profile['n_customers'] / len(rfm) * 100).round(1)
profile['pct_revenue']   = (profile['monetary_total'] / rfm['monetary'].sum() * 100).round(1)

print(profile.sort_values('monetary_mean', ascending=False))

from sklearn.preprocessing import MinMaxScaler
heatmap_data = profile[['recency_mean','frequency_mean','monetary_mean']].copy()
heatmap_data['recency_mean']= heatmap_data['recency_mean'].max() - heatmap_data['recency_mean']

mms = MinMaxScaler()
heatmap_normalized = pd.DataFrame(mms.fit_transform(heatmap_data),
                                  columns=['recency(normalized)', 'frequency', 'monetary'])

plt.figure(figsize=(8,5))
sns.heatmap(
    heatmap_normalized,
    annot=profile[['recency_mean', 'frequency_mean', 'monetary_mean']].values,
    fmt='.0f',
    cmap='RdYlGn',
    linewidths=0.5,
    cbar_kws={'label': '0 = worst, 1 = best'}
)

plt.title('Cluster profiles — raw values shown, color = relative rank')
plt.ylabel('Cluster')
plt.tight_layout()
plt.show()

# You will need to adjust this mapping after reading your profile table
# This is a starting point based on typical Online Retail results

segment_map = {
    2: 'Champions',       # recent=7d, freq=21, monetary=£13.8k — your revenue engine
    0: 'Loyal',           # recent=39d, freq=7, monetary=£3k — solid reliable base
    3: 'Promising',       # recent=10d, freq=4, monetary=£1.2k — new, showing intent
    1: 'At-Risk',         # recent=112d, freq=3, monetary=£1.2k — drifting away
    5: 'Hibernating',     # recent=38d, freq=1.4, monetary=£314 — barely engaged
    4: 'Lost'             # recent=233d, freq=1.2, monetary=£259 — effectively gone
}

rfm['segment'] = rfm['cluster'].map(segment_map)

# Final summary
summary = rfm.groupby('segment').agg(
    customers   = ('CustomerID', 'count'),
    avg_recency = ('recency',   'mean'),
    avg_freq    = ('frequency', 'mean'),
    avg_monetary= ('monetary',  'mean'),
    total_rev   = ('monetary',  'sum')
).round(1)

summary['pct_revenue'] = (summary['total_rev'] / rfm['monetary'].sum() * 100).round(1)
print(summary.sort_values('avg_monetary', ascending=False))

rfm.head()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

segment_order = ['Champions', 'Loyal', 'At-Risk', 'Promising', 'Hibernating', 'Lost']
colors = ['#1D9E75', '#7F77DD', '#D85A30', '#5DCAA5', '#B4B2A9', '#888780']

summary_sorted = summary.loc[segment_order]

# Customer share
axes[0].barh(segment_order, summary_sorted['customers'], color=colors)
axes[0].set_title('Customers per segment')
axes[0].set_xlabel('Number of customers')
for i, (val, pct) in enumerate(zip(summary_sorted['customers'],
                                    summary_sorted['customers']/summary_sorted['customers'].sum()*100)):
    axes[0].text(val + 10, i, f'{pct:.1f}%', va='center', fontsize=10)

# Revenue share
axes[1].barh(segment_order, summary_sorted['pct_revenue'], color=colors)
axes[1].set_title('Revenue share per segment (%)')
axes[1].set_xlabel('% of total revenue')
for i, val in enumerate(summary_sorted['pct_revenue']):
    axes[1].text(val + 0.3, i, f'{val:.1f}%', va='center', fontsize=10)

plt.tight_layout()
plt.show()

snake_data = rfm.groupby('segment')[['recency','frequency', 'monetary']].mean()
snake_data['recency'] = snake_data['recency'].max() - snake_data['recency']
snake_normalized = pd.DataFrame(mms.fit_transform(snake_data),
                                columns=['recency', 'frequency', 'monetary'], index=snake_data.index)

plt.figure(figsize=(9, 5))
colors_map = {
    'Champions':   '#1D9E75',
    'Loyal':       '#7F77DD',
    'Promising':   '#5DCAA5',
    'At-Risk':     '#D85A30',
    'Hibernating': "#66DF62",
    'Lost':        "#0A0262"
}

for segment in snake_normalized.index:
    plt.plot(
        snake_normalized.columns,
        snake_normalized.loc[segment],
        marker='o',
        linewidth=2.5,
        label=segment,
        color=colors_map.get(segment, 'black')
    )

plt.title('RFM snake plot — behavioral fingerprint by segment')
plt.ylabel('Normalized score (higher = better)')
plt.ylim(-0.05, 1.05)
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 6))

for segment, color in colors_map.items():
    subset = rfm[rfm['segment'] == segment]
    ax.scatter(
        subset['recency'],
        subset['monetary'],
        s=subset['frequency'] * 8,   # bubble size = frequency
        alpha=0.7,
        label=segment,
        color=color
    )

ax.set_xlabel('Recency (days since last purchase) — lower is better')
ax.set_ylabel('Monetary value (£)')
ax.set_title('Customer segments — size = frequency')
ax.legend()
plt.tight_layout()
plt.show()

output = rfm[['CustomerID', 'recency', 'frequency', 'monetary', 'segment']].copy()
output.columns = ['CustomerID', 'Recency_days', 'Frequency_orders', 'Monetary_GBP', 'Segment']
output = output.sort_values('Monetary_GBP', ascending=False)

output.to_csv('rfm_segments.csv', index=False)
print(f"Exported {len(output)} customers to rfm_segments.csv")
output.head(10)

from scipy import stats

def monetary_trend(group):
    if len(group)<3:
        return
    order_totals = group.groupby('InvoiceNo')['TotalPrice'].sum().reset_index()
    order_totals = order_totals.sort_values('InvoiceNo')
    x = np.arange(len(order_totals))
    slope, _,_,_, _= stats.linregress(x, order_totals['TotalPrice'])
    return round(slope,4)

trend = df.groupby('CustomerID').apply(monetary_trend).reset_index()
trend.columns = ['CustomerID', 'monetary_trend']
print(trend.describe())

import matplotlib.pyplot as plt
import seaborn as sns

def plot_customer_trend(customer_id, df_clean):
    # Prepare the data
    group = df_clean[df_clean['CustomerID'] == customer_id]
    order_totals = group.groupby('InvoiceNo')['TotalPrice'].sum().reset_index()
    order_totals = order_totals.sort_values('InvoiceNo')
    order_totals['Order_Sequence'] = range(len(order_totals))

    # Plot
    plt.figure(figsize=(10, 5))
    sns.regplot(data=order_totals, x='Order_Sequence', y='TotalPrice', 
                scatter_kws={"color": "blue"}, line_kws={"color": "red"})
    
    plt.title(f"Monetary Trend for Customer {customer_id}")
    plt.xlabel("Order Sequence (Time)")
    plt.ylabel("Order Total ($)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()


plot_customer_trend(trend['CustomerID'][5], df)

plt.figure(figsize=(10, 6))
sns.histplot(np.log1p(trend['monetary_trend']), bins=50, kde=True, color='purple')
plt.axvline(0, color='red', linestyle='--') # The "Break-even" line
plt.title("Distribution of Customer Monetary Trends")
plt.xlabel("Slope (Growth/Decline Rate)")
plt.ylabel("Number of Customers")
plt.show()



def inter_purchase_time(group):
    dates = group['InvoiceDate'].sort_values().unique()
    if len(dates) < 2:
        return np.nan  # only one purchase, no gap to measure
    gaps = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
    return round(np.mean(gaps), 1)

ipt = df.groupby('CustomerID').apply(inter_purchase_time).reset_index()
ipt.columns = ['CustomerID', 'avg_days_between_purchases']

# Customers with only one purchase get NaN — fill with a high value
# representing "we don't know their rhythm, assume infrequent"
ipt['avg_days_between_purchases'] = ipt['avg_days_between_purchases'].fillna(
    ipt['avg_days_between_purchases'].median() * 2
)

# Cell 28 — Purchase velocity
# Are they buying faster or slower in recent months vs historically?
# Compares avg gap in last 2 purchases vs overall avg gap
# Negative = accelerating (buying faster). Positive = decelerating.

def purchase_velocity(group):
    dates = sorted(group['InvoiceDate'].unique())
    if len(dates) < 3:
        return 0.0
    all_gaps = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
    recent_gap = all_gaps[-1]
    historical_avg = np.mean(all_gaps[:-1])
    return round(recent_gap - historical_avg, 1)

velocity = df.groupby('CustomerID').apply(purchase_velocity).reset_index()
velocity.columns = ['CustomerID', 'purchase_velocity']

#Product and category diversity

diversity = df.groupby('CustomerID').agg(
    n_unique_products   = ('StockCode',   'nunique'),
    n_unique_invoices   = ('InvoiceNo',   'nunique'),
    avg_basket_size     = ('Quantity',    'mean'),
    avg_items_per_order = ('StockCode',   lambda x: x.nunique() / 
                           df.loc[x.index, 'InvoiceNo'].nunique())
).reset_index()

diversity['avg_basket_size'] = diversity['avg_basket_size'].round(1)
diversity['avg_items_per_order'] = diversity['avg_items_per_order'].round(1)

print(diversity.describe())

diversity.head(10)

# Cell 30 — Order value statistics

def order_value_stats(group):
    order_vals = group.groupby('InvoiceNo')['TotalPrice'].sum()
    return pd.Series({
        'avg_order_value'    : round(order_vals.mean(), 2),
        'max_order_value'    : round(order_vals.max(), 2),
        'min_order_value'    : round(order_vals.min(), 2),
        'std_order_value'    : round(order_vals.std(ddof=0), 2),  # spending consistency
        'cv_order_value'     : round(order_vals.std(ddof=0) / order_vals.mean(), 4)
        if order_vals.mean() > 0 else 0  # coefficient of variation
    })

order_stats = df.groupby('CustomerID').apply(order_value_stats).reset_index()

# Cell 31 — Customer age and early behavior
# T = days between first and last purchase (customer lifespan so far)
# Early behavior = did they buy again within 30 days of first purchase?
# Customers who buy twice quickly are much more likely to become loyal

customer_dates = df.groupby('CustomerID')['InvoiceDate'].agg(['min', 'max'])
customer_dates.columns = ['first_purchase', 'last_purchase']
customer_dates['T'] = (reference_date - customer_dates['first_purchase']).dt.days
customer_dates['early_repeat'] = (
    (customer_dates['last_purchase'] - customer_dates['first_purchase']).dt.days < 30
).astype(int)

customer_dates = customer_dates.reset_index()

# Cell 32 — Second-to-last recency and recency consistency

def recency_features(group):
    dates = sorted(group['InvoiceDate'].unique(), reverse=True)
    
    # Days since second-to-last purchase
    if len(dates) >= 2:
        days_since_second = (reference_date - dates[1]).days
    else:
        days_since_second = (reference_date - dates[0]).days  # same as recency
    
    # Recency consistency — std of all inter-purchase gaps
    if len(dates) >= 3:
        gaps = [(dates[i] - dates[i+1]).days for i in range(len(dates)-1)]
        recency_std = round(np.std(gaps), 1)
    else:
        recency_std = 0.0
    
    return pd.Series({
        'days_since_second_purchase': days_since_second,
        'recency_consistency'       : recency_std
    })

recency_refined = df.groupby('CustomerID').apply(recency_features).reset_index()

# Cell 33 — Merge all feature groups

advanced_features = rfm[['CustomerID', 'recency', 'frequency', 'monetary', 'segment']].copy()

for df_feat in [trend, ipt, velocity, diversity, order_stats, customer_dates[['CustomerID','T','early_repeat']], recency_refined]:
    advanced_features = advanced_features.merge(df_feat, on='CustomerID', how='left')

# Handle any remaining nulls
advanced_features = advanced_features.fillna(advanced_features.median(numeric_only=True))

print(f"Feature table shape: {advanced_features.shape}")
print(f"\nFeatures built: {advanced_features.shape[1] - 2}")  # subtract CustomerID and segment
print(advanced_features.head())

feature_cols = advanced_features.select_dtypes(include=np.number).columns.tolist()
feature_cols = [c for c in feature_cols if c not in ['cluster']]

corr = advanced_features[feature_cols].corr()

plt.figure(figsize=(14, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr,
    mask=mask,
    cmap='RdYlGn',
    center=0,
    vmin=-1, vmax=1,
    annot=False,
    linewidths=0.3
)
plt.title('Feature correlation matrix')
plt.tight_layout()
plt.show()

# Flag pairs with correlation > 0.85
high_corr = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.85:
            high_corr.append((corr.columns[i], corr.columns[j], round(corr.iloc[i,j], 3)))

print("\nHighly correlated pairs (|r| > 0.85):")
for pair in high_corr:
    print(f"  {pair[0]}  ↔  {pair[1]}  →  r={pair[2]}")

from sklearn.decomposition import PCA

exclude = ['CustomerID', 'segment', 'cluster', 'first_purchase', 'last_purchase']
feature_cols = [c for c in advanced_features.select_dtypes(include=np.number).columns
                if c not in exclude]

x_scaled = scaler.fit_transform(advanced_features[feature_cols])
print(f"Scaled feature matrix shape: {x_scaled.shape}")

pca_full = PCA(random_state=42)
pca_full.fit(x_scaled)

cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure(figsize=(9, 4))
plt.plot(range(1, len(cumulative_variance)+1),
         cumulative_variance * 100,
         marker='o', color='#7F77DD', linewidth=2)
plt.axhline(y=85, color='#D85A30', linestyle='--', label='85% threshold')
plt.axhline(y=90, color='#1D9E75', linestyle='--', label='90% threshold')
plt.xlabel('Number of components')
plt.ylabel('Cumulative explained variance (%)')
plt.title('PCA — how many components to keep?')
plt.legend()
plt.tight_layout()
plt.show()

# Print exact numbers
for i, var in enumerate(cumulative_variance):
    print(f"Components {i+1}: {var*100:.1f}% variance explained")
    if var >= 0.90:
        print(f"\n→ Keep {i+1} components to explain 90% of variance")
        n_components = i + 1
        break

pca = PCA(n_components=8,random_state=42)
x_pca = pca.fit_transform(x_scaled)
print(f"new components lenght: {x_pca.shape[1]}")
print(f"Variance explained: {pca.explained_variance_ratio_.sum()*100:.1f}%")

component_df = pd.DataFrame(
    pca.components_,
    columns=feature_cols,
    index=[f'PC{i+1}' for i in range(n_components)]
)

print("\n--- What each component captures ---")
for pc in component_df.index:
    top = component_df.loc[pc].abs().nlargest(3)
    print(f"{pc}: {', '.join(top.index.tolist())}")

import hdbscan
all_features = advanced_features.copy()
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=50,    # minimum customers to form a segment
    min_samples=5,          # controls how conservative cluster boundaries are
    metric='euclidean',
    cluster_selection_method='eom'  # excess of mass — finds stable clusters
)

advanced_features['cluster_hdbscan'] = clusterer.fit_predict(x_pca)

# -1 means noise — customer didn't fit any cluster cleanly
n_clusters = len(set(advanced_features['cluster_hdbscan'])) - 1
n_noise = (advanced_features['cluster_hdbscan'] == -1).sum()

print(f"Clusters found: {n_clusters}")
print(f"Noise points:   {n_noise} ({n_noise/len(advanced_features)*100:.1f}%)")

advanced_features.head()

# Cell 47 — UMAP + HDBSCAN


import umap.umap_ as umap

reducer = umap.UMAP(
    n_components=2,    # 2D so we can visualize directly
    n_neighbors=40,    # larger = more global structure preserved
    min_dist=0.0,      # 0 = pack clusters tightly, better for HDBSCAN
    metric='euclidean',
    random_state=42
)

X_umap = reducer.fit_transform(x_scaled)

# Visualize before clustering — see the raw structure
plt.figure(figsize=(10, 7))
plt.scatter(X_umap[:, 0], X_umap[:, 1],
            c=advanced_features['monetary'],
            cmap='RdYlGn', alpha=0.6, s=15)
plt.colorbar(label='Monetary value (£)')
plt.title('UMAP projection — colored by monetary value')
plt.tight_layout()
plt.show()

# Cell 48 — HDBSCAN on UMAP space

hdb_umap = hdbscan.HDBSCAN(
    min_cluster_size=40,
    min_samples=5,
    metric='euclidean',
    cluster_selection_method='eom'
)

labels_umap = hdb_umap.fit_predict(X_umap)
advanced_features['cluster_umap'] = labels_umap

n_clusters_umap = len(set(labels_umap)) - (1 if -1 in labels_umap else 0)
n_noise_umap = (labels_umap == -1).sum()

print(f"Clusters found : {n_clusters_umap}")
print(f"Noise points   : {n_noise_umap} ({n_noise_umap/len(labels_umap)*100:.1f}%)")

# Profile whatever clusters UMAP+HDBSCAN finds
profile_umap = advanced_features[labels_umap != -1].groupby('cluster_umap').agg(
    n_customers   = ('CustomerID', 'count'),
    recency_mean  = ('recency',    'mean'),
    freq_mean     = ('frequency',  'mean'),
    monetary_mean = ('monetary',   'mean'),
    trend_mean    = ('monetary_trend', 'mean')
).round(1)

profile_umap['pct_revenue'] = (
    advanced_features[labels_umap != -1]
    .groupby('cluster_umap')['monetary'].sum() /
    advanced_features['monetary'].sum() * 100
).round(1).values

print(profile_umap.sort_values('monetary_mean', ascending=False))

# Cell 49 — Visualize UMAP clusters
# This is the most important plot in this entire step
# It shows you the actual shape of your customer space

plt.figure(figsize=(10, 7))

colors_umap = ['#1D9E75', '#7F77DD', '#D85A30', '#5DCAA5',
               '#B4B2A9', '#888780', '#BA7517', '#D4537E']

unique_labels = sorted(set(labels_umap))
for label in unique_labels:
    mask = labels_umap == label
    color = "#000000" if label == -1 else colors_umap[label % len(colors_umap)]
    name  = 'Noise' if label == -1 else f'Cluster {label}'
    plt.scatter(X_umap[mask, 0], X_umap[mask, 1],
                c=color, label=name, alpha=0.6, s=15)

plt.title('UMAP projection — HDBSCAN clusters')
plt.legend(markerscale=2)
plt.tight_layout()
plt.show()

# Cell 53 — BIC validation for 8 components
# We need to confirm 8 is still BIC-optimal
# after our architecture decision

from sklearn.mixture import GaussianMixture
import numpy as np

bic_scores = []
aic_scores = []
K_range = range(2, 13)

for k in K_range:
    gmm_k = GaussianMixture(
        n_components=k,
        covariance_type='full',
        n_init=5,
        random_state=42
    )
    gmm_k.fit(x_pca)
    bic_scores.append(gmm_k.bic(x_pca))
    aic_scores.append(gmm_k.aic(x_pca))
    print(f"K={k:2d}  BIC={bic_scores[-1]:,.1f}  AIC={aic_scores[-1]:,.1f}")

# Plot both
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].plot(K_range, bic_scores, marker='o', color='#7F77DD', linewidth=2)
axes[0].set_title('BIC — lower is better')
axes[0].set_xlabel('K')
axes[0].set_ylabel('BIC')
axes[0].set_xticks(K_range)

axes[1].plot(K_range, aic_scores, marker='o', color='#1D9E75', linewidth=2)
axes[1].set_title('AIC — lower is better')
axes[1].set_xlabel('K')
axes[1].set_ylabel('AIC')
axes[1].set_xticks(K_range)

plt.tight_layout()
plt.show()

bic_optimal = list(K_range)[np.argmin(bic_scores)]
aic_optimal = list(K_range)[np.argmin(aic_scores)]
print(f"\nBIC optimal K: {bic_optimal}")
print(f"AIC optimal K: {aic_optimal}")

# Cell 53b — Fit GMM with K=12 (math-optimal)

gmm_12 = GaussianMixture(
    n_components=8,
    covariance_type='full',
    n_init=10,
    max_iter=300,
    random_state=42
)

gmm_12.fit(x_pca)
advanced_features['cluster_gmm12'] = gmm_12.predict(x_pca)

proba_12 = gmm_12.predict_proba(x_pca)
advanced_features['gmm_confidence'] = proba_12.max(axis=1)

# Full profile of all 12 clusters
profile_12 = advanced_features.groupby('cluster_gmm12').agg(
    n_customers   = ('CustomerID',                 'count'),
    recency_mean  = ('recency',                    'mean'),
    freq_mean     = ('frequency',                  'mean'),
    monetary_mean = ('monetary',                   'mean'),
    monetary_median=('monetary',                   'median'),
    trend_mean    = ('monetary_trend',             'mean'),
    regularity    = ('avg_days_between_purchases', 'mean'),
    cv_mean       = ('cv_order_value',             'mean'),
    confidence    = ('gmm_confidence',             'mean'),
).round(2)

profile_12['pct_customers'] = (
    profile_12['n_customers'] / len(advanced_features) * 100
).round(1)

profile_12['pct_revenue'] = (
    advanced_features.groupby('cluster_gmm12')['monetary'].sum() /
    advanced_features['monetary'].sum() * 100
).round(1).values

print(profile_12.sort_values('monetary_mean', ascending=False).to_string())

# Cell 54b — Merge map (fill after profiling)
# Replace values after I help you read the 12-cluster table

merge_map = {
    0:  'Champions',            # placeholder — update after profiling
    1:  'Champions',            # example: two Champion-like clusters merge
    2:  'Loyal',
    3:  'Loyal',
    4:  'Promising - Growing',
    5:  'Promising - Stalling',
    6:  'At-Risk',
    7:  'At-Risk',              # example: two At-Risk clusters merge
    8:  'Hibernating',
    9:  'Lost',
    10: 'Lost',                 # example: two Lost clusters merge
    11: 'VIP'
}

advanced_features['segment_merged'] = advanced_features['cluster_gmm12'].map(merge_map)

# Verify merged distribution
merged_profile = advanced_features.groupby('segment_merged').agg(
    n_customers   = ('CustomerID', 'count'),
    recency_mean  = ('recency',    'mean'),
    freq_mean     = ('frequency',  'mean'),
    monetary_mean = ('monetary',   'mean'),
    trend_mean    = ('monetary_trend', 'mean'),
    pct_revenue   = ('monetary',   'sum')
).round(2)

merged_profile['pct_revenue'] = (
    merged_profile['pct_revenue'] /
    advanced_features['monetary'].sum() * 100
).round(1)

print(merged_profile.sort_values('monetary_mean', ascending=False).to_string())

# Cell 55b — Print the raw 12-cluster profile
# No labels yet — just numbers
# Sort by monetary_mean descending so we read from richest to poorest

profile_12_raw = advanced_features.groupby('cluster_gmm12').agg(
    n_customers    = ('CustomerID',                 'count'),
    recency_mean   = ('recency',                    'mean'),
    freq_mean      = ('frequency',                  'mean'),
    monetary_mean  = ('monetary',                   'mean'),
    monetary_median= ('monetary',                   'median'),
    trend_mean     = ('monetary_trend',             'mean'),
    regularity     = ('avg_days_between_purchases', 'mean'),
    cv_mean        = ('cv_order_value',             'mean'),
    outlier_mean   = ('outlier_score',              'mean'),
    is_noise_rate  = ('is_noise',                   'mean'),
).round(2)

profile_12_raw['pct_customers'] = (
    profile_12_raw['n_customers'] / len(advanced_features) * 100
).round(1)

profile_12_raw['pct_revenue'] = (
    advanced_features.groupby('cluster_gmm12')['monetary'].sum() /
    advanced_features['monetary'].sum() * 100
).round(1).values

print(profile_12_raw.sort_values('monetary_mean', ascending=False).to_string())

