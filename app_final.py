import os
import pickle
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ============================================================
# PROJECT 730 - BOOK RECOMMENDATION SYSTEM
# Built from the supplied EDA and MODEL BUILDING notebooks.
#
# Required files in the same folder as app.py:
#   Users.csv
#   Books.csv
#   Ratings.csv
#   project730_model_small.pkl
#
# The supplied model notebook saves SVD factors, the user-item
# matrix, lookup dictionaries, and popularity statistics.
# This app uses SVD + popularity. The KNN estimators are not
# saved by the supplied notebook, so they are not invoked here.
# ============================================================

st.set_page_config(
    page_title="Project 730 | Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background: #f7f8fc;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(110deg, #172554 0%, #1d4ed8 65%, #4f46e5 100%);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0;}
    .hero p {color: #e0e7ff; margin: 0;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5e7eb;
        padding: 12px; border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def path_for(filename):
    return os.path.join(BASE_DIR, filename)


@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = path_for(filename)
    if not os.path.exists(path):
        path += ".gz"  # fall back to the compressed copy
    if not os.path.exists(path):
        return None
    # Keep ISBN as text to preserve leading zeros and ISBN values ending in X.
    if filename in ("Books.csv", "Ratings.csv"):
        return pd.read_csv(path, dtype={"ISBN": str}, low_memory=False)
    return pd.read_csv(path, low_memory=False)


@st.cache_resource(show_spinner="Loading trained recommendation model...")
def load_model():
    model_path = path_for("project730_model_small.pkl")
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as file:
        return pickle.load(file)


def isbn_text(value):
    """Normalize ISBN values for joining display metadata."""
    if pd.isna(value):
        return ""
    value = str(value).strip()
    # Convert values such as 1234567890.0 back to their integer text.
    if value.endswith(".0"):
        value = value[:-2]
    return value


def prepare_books(frame):
    frame = frame.copy()
    if "ISBN" not in frame.columns:
        st.error("Books.csv must contain an 'ISBN' column.")
        st.stop()

    frame["ISBN_key"] = frame["ISBN"].map(isbn_text)
    frame = frame.drop_duplicates(subset=["ISBN_key"], keep="first")

    for col in ["Book-Title", "Book-Author", "Publisher"]:
        if col not in frame.columns:
            frame[col] = "Unknown"

    return frame


def cover_url(row):
    for col in ["Image-URL-M", "Image-URL-L", "Image-URL-S"]:
        value = row.get(col)
        if pd.notna(value):
            value = str(value).strip()
            if value.startswith(("http://", "https://")):
                return value
    return None


def show_book_cards(frame, columns=4, score_col=None):
    if frame is None or frame.empty:
        st.info("No books are available for this selection.")
        return

    for start in range(0, len(frame), columns):
        card_cols = st.columns(columns)
        subset = frame.iloc[start:start + columns]

        for col, (_, book) in zip(card_cols, subset.iterrows()):
            with col:
                image = cover_url(book)
                if image:
                    st.image(image, use_container_width=True)
                else:
                    st.markdown(
                        "<div style='height:190px;background:#e8edf7;"
                        "border-radius:12px;display:flex;align-items:center;"
                        "justify-content:center;font-size:54px;'>📖</div>",
                        unsafe_allow_html=True,
                    )

                title = str(book.get("Book-Title", "Unknown title"))
                author = str(book.get("Book-Author", "Unknown author"))
                st.markdown(f"**{title[:90]}**")
                st.caption(f"by {author[:70]}")

                if score_col and score_col in book.index and pd.notna(book[score_col]):
                    st.caption(f"{score_col.replace('_', ' ')}: {float(book[score_col]):.2f}")

                if "Average_Rating" in book.index and pd.notna(book["Average_Rating"]):
                    count = book.get("Rating_Count", 0)
                    st.caption(f"⭐ {float(book['Average_Rating']):.2f} · {int(count)} ratings")

                publisher = book.get("Publisher")
                if pd.notna(publisher) and str(publisher).strip():
                    st.caption(f"Publisher: {str(publisher)[:55]}")


def popularity_recommendations(model, book_catalog, n=10):
    stats = model.get("book_stats")
    if stats is None or len(stats) == 0:
        return pd.DataFrame()

    stats = stats.copy()
    stats["ISBN_key"] = stats["ISBN"].map(isbn_text)
    result = stats.merge(book_catalog, on="ISBN_key", how="left")
    result = result.sort_values("Weighted_Rating", ascending=False)
    return result.drop_duplicates("ISBN_key").head(n)


def personalized_recommendations(model, book_catalog, user_value, n=10):
    required = [
        "book_isbns", "rated_books", "user_factors", "book_factors",
        "user_to_index", "book_to_index",
    ]
    if any(key not in model for key in required):
        raise KeyError("The saved pickle is missing one or more required SVD artifacts.")

    user_map = model["user_to_index"]
    user_factors = np.asarray(model["user_factors"])
    book_factors = np.asarray(model["book_factors"])

    # User IDs in the supplied notebook are generally integers.
    candidate_ids = [user_value]
    try:
        candidate_ids.append(int(user_value))
    except (TypeError, ValueError):
        pass

    matched_id = next((value for value in candidate_ids if value in user_map), None)
    if matched_id is None:
        return pd.DataFrame(), False

    user_index = user_map[matched_id]

    # Compute scores for this user only; avoid building a dense
    # all-users x all-books prediction matrix in the Streamlit app.
    scores = np.asarray(user_factors[user_index] @ book_factors.T).ravel()

    # Hide books that this user already rated.
    rated_indices = model["rated_books"].get(matched_id, [])
    scores[rated_indices] = -np.inf

    available = np.flatnonzero(np.isfinite(scores))
    if len(available) == 0:
        return pd.DataFrame(), True

    best_indices = available[np.argsort(scores[available])[::-1][:n]]
    isbn_values = [model["book_isbns"][index] for index in best_indices]

    recs = pd.DataFrame({
        "ISBN_key": [isbn_text(value) for value in isbn_values],
        "Predicted_Rating": scores[best_indices],
    })
    recs = recs.merge(book_catalog, on="ISBN_key", how="left")
    recs = recs.drop_duplicates("ISBN_key")
    return recs, True


def search_catalog(catalog, query, n=60):
    query = query.strip()
    if not query:
        return catalog.head(n)

    fields = ["Book-Title", "Book-Author", "Publisher", "ISBN_key"]
    mask = pd.Series(False, index=catalog.index)
    for field in fields:
        if field in catalog.columns:
            mask |= catalog[field].fillna("").astype(str).str.contains(
                query, case=False, regex=False
            )
    return catalog.loc[mask].head(n)


# ---------------------------- Header ----------------------------

st.markdown(
    """
    <div class="hero">
        <h1>📚 Project 730 — Book Recommendation System</h1>
        <p>Find your next read with personalized recommendations and popular books.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- Load files ----------------------------

users = load_csv("Users.csv")
books_raw = load_csv("Books.csv")
ratings = load_csv("Ratings.csv")
model = load_model()

missing_files = [
    name for name, obj in [
        ("Books.csv", books_raw),
        ("project730_model_small.pkl", model),
    ] if obj is None
]

if missing_files:
    st.error("Required project file(s) not found: " + ", ".join(missing_files))
    st.markdown(
        """
        **Keep these files together in one folder:**
        ```text
        Project_730/
        ├── app.py
        ├── Users.csv
        ├── Books.csv
        ├── Ratings.csv
        └── project730_model_small.pkl
        ```
        Run all cells in your Model Building notebook first. Its final save step
        creates the full model; then run `shrink_model.py` to create
        `project730_model_small.pkl`.
        """
    )
    st.stop()

book_catalog = prepare_books(books_raw)

# ------------------------------ Sidebar ------------------------------

st.sidebar.title("📚 Project Navigation")
page = st.sidebar.radio(
    "Select a page",
    [
        "Home Dashboard",
        "Personalized Recommendations",
        "Popular Books",
        "Search Books",
        "About Project",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("Project 730 · Book Recommendation System")

# ------------------------------ Home ------------------------------

if page == "Home Dashboard":
    st.subheader("Project Overview")

    trained_users = len(model.get("user_to_index", {}))
    trained_books = len(model.get("book_to_index", {}))
    total_users = len(users) if users is not None else trained_users
    total_ratings = len(ratings) if ratings is not None else 0

    a, b, c, d = st.columns(4)
    a.metric("Books in catalogue", f"{len(book_catalog):,}")
    b.metric("Users in dataset", f"{total_users:,}")
    c.metric("Rating records", f"{total_ratings:,}")
    d.metric("Users in trained model", f"{trained_users:,}")

    st.markdown("### Explore the system")
    left, right = st.columns(2)
    with left:
        st.info("**Personalized Recommendations**\n\nEnter a User ID included in model training to receive SVD recommendations.")
    with right:
        st.info("**Popular Books**\n\nBrowse books ranked using the weighted-rating formula from your model notebook.")

    st.markdown("### Popular books")
    show_book_cards(popularity_recommendations(model, book_catalog, n=8), columns=4)

# ------------------------ Personalized recommendations ------------------------

elif page == "Personalized Recommendations":
    st.subheader("Personalized Book Recommendations")
    st.write(
        "Enter a User ID that is present in the trained model. "
        "Previously rated books are excluded from the suggestions."
    )

    user_ids = list(model.get("user_to_index", {}).keys())
    if not user_ids:
        st.error("No users were found in the saved model.")
        st.stop()

    first_user = str(user_ids[0])
    user_input = st.text_input("User ID", value=first_user)
    number = st.slider("Number of books to recommend", 5, 20, 10)

    if st.button("Recommend Books", type="primary"):
        try:
            recommendations, found = personalized_recommendations(
                model, book_catalog, user_input.strip(), n=number
            )
            if not found:
                st.warning(
                    "That User ID is not included in the trained model. "
                    "Please use a User ID from the training data."
                )
                st.markdown("Here are popular books instead:")
                show_book_cards(
                    popularity_recommendations(model, book_catalog, n=number),
                    columns=4,
                )
            elif recommendations.empty:
                st.info("No recommendations could be generated for this user.")
            else:
                st.success(f"Generated {len(recommendations)} book recommendations.")
                show_book_cards(
                    recommendations,
                    columns=4,
                    score_col="Predicted_Rating",
                )
                with st.expander("View recommendation table"):
                    display_cols = [
                        col for col in [
                            "ISBN_key", "Book-Title", "Book-Author",
                            "Predicted_Rating", "Publisher"
                        ] if col in recommendations.columns
                    ]
                    st.dataframe(
                        recommendations[display_cols],
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Could not generate recommendations: {exc}")

    with st.expander("Sample User IDs from the trained model"):
        st.write(", ".join(str(value) for value in user_ids[:25]))

# ------------------------------ Popular books ------------------------------

elif page == "Popular Books":
    st.subheader("Popular Books")
    st.write(
        "The list uses the weighted rating calculated in the model notebook. "
        "The formula considers both average rating and rating count."
    )

    number = st.slider("Number of books", 5, 50, 20)
    popular = popularity_recommendations(model, book_catalog, n=number)
    show_book_cards(popular, columns=4, score_col="Weighted_Rating")

    if not popular.empty:
        cols = [
            col for col in [
                "ISBN_key", "Book-Title", "Book-Author",
                "Average_Rating", "Rating_Count", "Weighted_Rating"
            ] if col in popular.columns
        ]
        with st.expander("View popularity ranking data"):
            st.dataframe(popular[cols], use_container_width=True)

# -------------------------------- Search --------------------------------

elif page == "Search Books":
    st.subheader("Search the Book Catalogue")
    query = st.text_input(
        "Book title, author, publisher, or ISBN",
        placeholder="Try searching for a book or author",
    )
    matches = search_catalog(book_catalog, query, n=60)
    st.caption(f"Showing {len(matches):,} matching book(s).")
    show_book_cards(matches, columns=4)

# -------------------------------- About --------------------------------

elif page == "About Project":
    st.subheader("About Project 730")
    st.write(
        "This application is based on the EDA and Model Building notebooks "
        "provided for the Book Recommendation System."
    )

    st.markdown("### Input datasets")
    st.markdown(
        """
        - **Users.csv:** User-ID, Location, Age
        - **Books.csv:** ISBN, Book-Title, Book-Author, Year-Of-Publication,
          Publisher, and available book-cover URL fields
        - **Ratings.csv:** User-ID, ISBN, Book-Rating
        """
    )

    st.markdown("### Methods in the model notebook")
    st.markdown(
        """
        1. **Popularity-Based Recommendation:** weighted book-rating score.
        2. **User-Based Collaborative Filtering:** cosine-neighbour search between users.
        3. **Item-Based Collaborative Filtering:** cosine-neighbour search between books.
        4. **SVD Matrix Factorization:** latent user and book factors.
        """
    )
    st.warning(
        "The supplied notebook saves the SVD factors and popularity statistics, "
        "but does not save the fitted KNN objects. Therefore, this Streamlit app "
        "uses SVD for personalized recommendations and the popularity model for "
        "the popular-books page."
    )

st.markdown("---")
st.caption("Project 730 | Book Recommendation System")
