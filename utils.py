import pandas as pd
import numpy as np

def load_csv(file):
    if isinstance(file, str):
        return pd.read_csv(file)
    return pd.read_csv(file)

def handle_missing(df, method='drop'):
    df = df.copy()
    if method == 'drop':
        return df.dropna()
    if method == 'mean':
        return df.fillna(df.mean(numeric_only=True))
    if method == 'median':
        return df.fillna(df.median(numeric_only=True))
    if method == 'mode':
        for col in df.columns:
            mode = df[col].mode()
            if not mode.empty:
                df[col] = df[col].fillna(mode.iloc[0])
        return df
    return df

def basic_stats(df):
    stats = {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing': df.isna().sum().to_dict(),
        'description': df.describe(include='all').to_dict()
    }
    return stats

def numeric_corr_pairs(df, top_n=5):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2:
        return []
    corr = num.corr().abs()
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            pairs.append((cols[i], cols[j], corr.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_n]

def fit_linear(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    mask = ~np.isnan(x) & ~np.isnan(y)
    if mask.sum() < 2:
        return None
    x = x[mask]
    y = y[mask]
    coef, intercept = np.polyfit(x, y, 1)
    pred = coef * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else float('nan')
    return {'slope': float(coef), 'intercept': float(intercept), 'r2': float(r2)}

def generate_insights(df, target=None, top_k=3):
    insights = []
    n_rows, n_cols = df.shape
    insights.append(f"Dataset has {n_rows} rows and {n_cols} columns.")
    missing = df.isna().sum().sum()
    insights.append(f"Total missing values: {int(missing)}.")
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] >= 1:
        skewed = num.apply(lambda s: s.skew()).abs().sort_values(ascending=False)
        top_skew = skewed.index[0]
        insights.append(f"Most skewed numeric column: {top_skew} (skew={skewed.iloc[0]:.2f}).")
    corr_pairs = numeric_corr_pairs(df, top_n=top_k)
    if corr_pairs:
        for a, b, val in corr_pairs:
            insights.append(f"High correlation: {a} ↔ {b} (|corr|={val:.2f}).")
    if target and target in df.columns and df[target].dtype.kind in 'bifc':
        corr = df.corr().get(target).dropna().abs().sort_values(ascending=False)
        corr = corr.drop(labels=[target], errors='ignore')
        if not corr.empty:
            top = corr.index[0]
            insights.append(f"Top feature correlated with {target}: {top} (|corr|={corr.iloc[0]:.2f}).")
            lr = fit_linear(df[top], df[target])
            if lr:
                insights.append(f"Simple linear fit {top}→{target}: slope={lr['slope']:.3f}, R²={lr['r2']:.3f}.")
    return insights
