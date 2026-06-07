import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="t-SNE Dashboard",
    page_icon="📍",
    layout="wide"
)

df = pd.read_csv(
    "data/tsne_transformed.csv"
)

st.title("📍 t-SNE Dimensionality Reduction")

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Overview",
        "Transformed Data",
        "Statistics"
    ]
)

if page == "Overview":

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Original Features",
            "12"
        )

    with col2:
        st.metric(
            "Reduced Features",
            "2"
        )

    st.info("""
    t-SNE is a nonlinear dimensionality reduction technique.
    It preserves local relationships between data points and is
    commonly used for visualization.
    """)

elif page == "Transformed Data":

    st.subheader("t-SNE Output")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False),
        "tsne_transformed.csv",
        "text/csv"
    )

elif page == "Statistics":

    st.subheader("Dataset Statistics")

    st.write(df.describe())