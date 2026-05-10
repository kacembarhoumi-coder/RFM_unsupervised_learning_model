import pandas as pd
import numpy as np
from scipy import stats

def build_features(df):
    print("Building features...")
    reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    snapshot_date = reference_date

    # Basic RFM
    rfm = df.groupby('CustomerID').agg(
        recency   = ('InvoiceDate',  lambda x: (snapshot_date - x.max()).days),
        frequency = ('InvoiceNo',    'nunique'),
        monetary  = ('TotalPrice',   'sum')
    ).reset_index()

    # Monetary Trend
    def monetary_trend(group):
        if len(group) < 3:
            return 0.0
        order_totals = group.groupby('InvoiceNo')['TotalPrice'].sum().reset_index()
        order_totals = order_totals.sort_values('InvoiceNo')
        x = np.arange(len(order_totals))
        slope, _, _, _, _ = stats.linregress(x, order_totals['TotalPrice'])
        return round(slope, 4)

    trend = df.groupby('CustomerID').apply(monetary_trend).reset_index()
    trend.columns = ['CustomerID', 'monetary_trend']

    # Inter-purchase time
    def inter_purchase_time(group):
        dates = group['InvoiceDate'].sort_values().unique()
        if len(dates) < 2:
            return np.nan
        gaps = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
        return round(np.mean(gaps), 1)

    ipt = df.groupby('CustomerID').apply(inter_purchase_time).reset_index()
    ipt.columns = ['CustomerID', 'avg_days_between_purchases']
    ipt['avg_days_between_purchases'] = ipt['avg_days_between_purchases'].fillna(
        ipt['avg_days_between_purchases'].median() * 2
    )

    # Purchase velocity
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

    # Diversity
    diversity = df.groupby('CustomerID').agg(
        n_unique_products   = ('StockCode',   'nunique'),
        n_unique_invoices   = ('InvoiceNo',   'nunique'),
        avg_basket_size     = ('Quantity',    'mean'),
        avg_items_per_order = ('StockCode',   lambda x: x.nunique() / df.loc[x.index, 'InvoiceNo'].nunique() if df.loc[x.index, 'InvoiceNo'].nunique() > 0 else 0)
    ).reset_index()
    diversity['avg_basket_size'] = diversity['avg_basket_size'].round(1)
    diversity['avg_items_per_order'] = diversity['avg_items_per_order'].round(1)

    # Order stats
    def order_value_stats(group):
        order_vals = group.groupby('InvoiceNo')['TotalPrice'].sum()
        return pd.Series({
            'avg_order_value'    : round(order_vals.mean(), 2),
            'max_order_value'    : round(order_vals.max(), 2),
            'min_order_value'    : round(order_vals.min(), 2),
            'std_order_value'    : round(order_vals.std(ddof=0), 2),
            'cv_order_value'     : round(order_vals.std(ddof=0) / order_vals.mean(), 4) if order_vals.mean() > 0 else 0
        })

    order_stats = df.groupby('CustomerID').apply(order_value_stats).reset_index()

    # Customer age and early behavior
    customer_dates = df.groupby('CustomerID')['InvoiceDate'].agg(['min', 'max'])
    customer_dates.columns = ['first_purchase', 'last_purchase']
    customer_dates['T'] = (reference_date - customer_dates['first_purchase']).dt.days
    customer_dates['early_repeat'] = ((customer_dates['last_purchase'] - customer_dates['first_purchase']).dt.days < 30).astype(int)
    customer_dates = customer_dates.reset_index()

    # Recency features
    def recency_features(group):
        dates = sorted(group['InvoiceDate'].unique(), reverse=True)
        if len(dates) >= 2:
            days_since_second = (reference_date - dates[1]).days
        else:
            days_since_second = (reference_date - dates[0]).days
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

    # Merge all
    advanced_features = rfm.copy()
    for df_feat in [trend, ipt, velocity, diversity, order_stats, customer_dates[['CustomerID','T','early_repeat']], recency_refined]:
        advanced_features = advanced_features.merge(df_feat, on='CustomerID', how='left')

    # Fill NaNs
    advanced_features = advanced_features.fillna(advanced_features.median(numeric_only=True))

    print("Features built successfully.")
    return advanced_features
