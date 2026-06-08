import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO
import numpy as np

from utils import load_csv, handle_missing, basic_stats, numeric_corr_pairs, fit_linear, generate_insights


st.set_page_config(layout='wide', page_title='AI Data Analysis Dashboard')

st.title('AI-Powered Data Analysis Dashboard')

st.sidebar.header('Data')
uploaded = st.sidebar.file_uploader('Upload CSV', type=['csv'])
use_sample = st.sidebar.checkbox('Use sample dataset')

df = None
if uploaded is not None:
    df = load_csv(uploaded)
elif use_sample:
    df = load_csv('sample_data.csv')
else:
    st.info('Upload a CSV file or enable Use sample dataset from the sidebar.')

if df is not None:
    st.sidebar.header('Preprocessing')
    missing_method = st.sidebar.selectbox('Handle missing values', ['drop', 'mean', 'median', 'mode'])
    df_clean = handle_missing(df, method=missing_method)

    st.header('Dataset Preview')
    st.write(df_clean.head())

    st.header('Basic Statistics')
    stats = basic_stats(df_clean)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Shape & Types')
        st.write(f"Rows: {stats['shape'][0]}, Columns: {stats['shape'][1]}")
        st.write(pd.Series(stats['dtypes']))
    with col2:
        st.subheader('Missing values')
        st.write(pd.Series(stats['missing']))

    st.header('Visualizations')
    num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()

    viz_type = st.selectbox('Plot type', ['Histogram', 'Boxplot', 'Scatter', 'Heatmap', 'Pairplot'])
    if viz_type == 'Histogram' and num_cols:
        col = st.selectbox('Select column', num_cols)
        fig, ax = plt.subplots()
        sns.histplot(df_clean[col].dropna(), kde=True, ax=ax)
        st.pyplot(fig)
    if viz_type == 'Boxplot' and num_cols:
        col = st.selectbox('Select column', num_cols, key='box')
        fig, ax = plt.subplots()
        sns.boxplot(x=df_clean[col], ax=ax)
        st.pyplot(fig)
    if viz_type == 'Scatter' and len(num_cols) >= 2:
        x = st.selectbox('X', num_cols, key='sx')
        y = st.selectbox('Y', num_cols, index=1, key='sy')
        fig, ax = plt.subplots()
        sns.scatterplot(x=df_clean[x], y=df_clean[y], ax=ax)
        st.pyplot(fig)
    if viz_type == 'Heatmap' and len(num_cols) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt='.2f', ax=ax)
        st.pyplot(fig)
    if viz_type == 'Pairplot' and len(num_cols) >= 2:
        with st.spinner('Generating pairplot (may take a while)...'):
            pp = sns.pairplot(df_clean[num_cols].dropna().sample(min(200, len(df_clean))))
            st.pyplot(pp.fig)

    st.header('Correlation Analysis')
    top_pairs = numeric_corr_pairs(df_clean, top_n=10)
    if top_pairs:
        pairs_table = pd.DataFrame(top_pairs, columns=['feature_a', 'feature_b', 'abs_corr'])
        st.write(pairs_table)
    else:
        st.write('Not enough numeric columns for correlation analysis.')

    st.header('AI-Generated Insights')
    target = st.selectbox('Optional target column (for targeted insights)', [None] + df_clean.columns.tolist())
    insights = generate_insights(df_clean, target=target)
    for i in insights:
        st.write('- ' + i)

    if target and target in df_clean.columns and df_clean[target].dtype.kind in 'bifc':
        st.header('Simple Linear Fit for Top Correlated Feature')
        corr = df_clean.corr().get(target).abs().drop(labels=[target], errors='ignore').sort_values(ascending=False)
        if not corr.empty:
            top = corr.index[0]
            lr = fit_linear(df_clean[top], df_clean[target])
            if lr:
                st.write(f"Top feature: {top}")
                st.write(f"Slope: {lr['slope']:.4f}, Intercept: {lr['intercept']:.4f}, R²: {lr['r2']:.4f}")
                fig, ax = plt.subplots()
                ax.scatter(df_clean[top], df_clean[target], alpha=0.6)
                xs = np.linspace(np.nanmin(df_clean[top]), np.nanmax(df_clean[top]), 100)
                ax.plot(xs, lr['slope'] * xs + lr['intercept'], color='red')
                ax.set_xlabel(top)
                ax.set_ylabel(target)
                st.pyplot(fig)
    
    st.sidebar.markdown('---')
    st.sidebar.write('Built with Python, pandas, numpy, matplotlib, seaborn, Streamlit')
