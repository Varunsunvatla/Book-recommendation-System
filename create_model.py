
import pandas as pd
import numpy as np
import pickle

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

print("Loading Ratings Dataset...")

ratings = pd.read_csv(
    "Ratings.csv",
    dtype={"ISBN": str}
)

# Data preprocessing
ratings = ratings.dropna(
    subset=["User-ID", "ISBN", "Book-Rating"]
)

ratings["Book-Rating"] = pd.to_numeric(
    ratings["Book-Rating"], errors="coerce"
)

ratings = ratings.dropna(
    subset=["Book-Rating"]
)

ratings = ratings.drop_duplicates(
    subset=["User-ID", "ISBN"]
)

# Keep explicit ratings from 1 to 10
ratings = ratings[
    ratings["Book-Rating"].between(1, 10)
].copy()

print("Filtering users and books...")

user_counts = ratings["User-ID"].value_counts()
book_counts = ratings["ISBN"].value_counts()

active_users = user_counts[user_counts >= 5].index
popular_books = book_counts[book_counts >= 5].index

ratings = ratings[
    ratings["User-ID"].isin(active_users) &
    ratings["ISBN"].isin(popular_books)
].copy()

# Create user and book mappings
user_ids = sorted(ratings["User-ID"].unique())
book_isbns = sorted(ratings["ISBN"].astype(str).unique())

user_map = {v: i for i, v in enumerate(user_ids)}
book_map = {v: i for i, v in enumerate(book_isbns)}

rows = ratings["User-ID"].map(user_map).to_numpy()
cols = ratings["ISBN"].astype(str).map(book_map).to_numpy()
values = ratings["Book-Rating"].to_numpy(dtype=np.float32)

# Create sparse user-item matrix
matrix = csr_matrix(
    (values, (rows, cols)),
    shape=(len(user_ids), len(book_isbns)),
    dtype=np.float32
)

print("Training SVD Model...")

components = min(50, min(matrix.shape) - 1)

svd = TruncatedSVD(
    n_components=components,
    random_state=42,
    n_iter=7
)

user_factors = svd.fit_transform(matrix).astype(np.float32)
book_factors = svd.components_.T.astype(np.float32)

# Popularity calculation
book_stats = ratings.groupby("ISBN").agg(
    Average_Rating=("Book-Rating", "mean"),
    Rating_Count=("Book-Rating", "count")
).reset_index()

C = ratings["Book-Rating"].mean()
m = book_stats["Rating_Count"].quantile(0.75)

book_stats["Weighted_Rating"] = (
    (book_stats["Rating_Count"] /
     (book_stats["Rating_Count"] + m))
    * book_stats["Average_Rating"]
    +
    (m / (book_stats["Rating_Count"] + m)) * C
)

# Save model
model_artifacts = {
    "user_ids": user_ids,
    "book_isbns": book_isbns,
    "user_factors": user_factors,
    "book_factors": book_factors,
    "interactions": matrix,
    "book_stats": book_stats
}

with open("project730_model.pkl", "wb") as file:
    pickle.dump(
        model_artifacts,
        file,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print("--------------------------------")
print("MODEL CREATED SUCCESSFULLY!")
print("Users:", len(user_ids))
print("Books:", len(book_isbns))
print("Ratings:", len(ratings))
print("Model file: project730_model.pkl")
print("--------------------------------")
