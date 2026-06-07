import pandas as pd
import joblib

from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "data/cleaned_wine.csv"
)

X = df.select_dtypes(include="number")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=30
)

X_tsne = tsne.fit_transform(X_scaled)

tsne_df = pd.DataFrame(
    X_tsne,
    columns=["TSNE1", "TSNE2"]
)

tsne_df.to_csv(
    "data/tsne_transformed.csv",
    index=False
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("t-SNE completed successfully")