import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Book Recommender", layout="wide")

PLACEHOLDER = "https://placehold.co/120x180?text=No+Cover"


@st.cache_resource
def load_artifacts():
    names = ["user_item_pivot_table", "user_similarity_df", "book_image_map", "global_mean"]
    out = []
    for n in names:
        with open(f"models/{n}.pkl", "rb") as f:
            out.append(pickle.load(f))
    return out


pt, user_sim_df, image_map, global_mean = load_artifacts()


def recommend_books(user_id, top_n=5, k=20, min_raters=2, m=3):
    """User-based collaborative filtering with shrinkage toward the global mean."""
    if user_id not in pt.index:
        return []

    neighbours = user_sim_df.loc[user_id].drop(user_id).nlargest(k).index
    user_ratings = pt.loc[user_id]
    already_rated = user_ratings[user_ratings > 0].index

    rated = pt.loc[neighbours].where(pt.loc[neighbours] > 0)   # unrated -> NaN
    n_raters = rated.notna().sum()
    scores = (rated.sum() + m * global_mean) / (n_raters + m)

    scores = scores[n_raters >= min_raters].drop(already_rated, errors="ignore")
    top = scores.nlargest(top_n)

    return [
        (title, float(score), int(n_raters[title]), image_map.get(title, PLACEHOLDER))
        for title, score in top.items()
    ]


# ---------------- UI ----------------
st.title("📚 Book Recommender")
st.markdown("Personalized book recommendations based on readers with similar taste.")

col_a, col_b = st.columns([1, 2])
with col_a:
    user_id = st.selectbox("Select a User ID", pt.index)
    top_n = st.slider("Number of recommendations", 1, 10, 5)

# Show what this user already likes
with col_b:
    liked = pt.loc[user_id]
    liked = liked[liked > 0].sort_values(ascending=False).head(5)
    st.markdown("**Highest-rated books by this user**")
    for title, rating in liked.items():
        st.write(f"• {title} ({int(rating)}/10)")

if st.button("Get Recommendations", type="primary"):
    recs = recommend_books(user_id, top_n)
    if not recs:
        st.warning("No recommendations available for this user.")
    else:
        st.subheader(f"Top {len(recs)} recommendations for User {user_id}")
        for row_start in range(0, len(recs), 5):
            cols = st.columns(5)
            for col, (title, score, n, img) in zip(cols, recs[row_start:row_start + 5]):
                with col:
                    st.image(img, width=130)
                    st.markdown(f"**{title}**")
                    st.caption(f"Predicted rating: {score:.1f}/10 · based on {n} similar readers")

with st.expander("How it works"):
    st.write(
        "The app finds the 20 users whose ratings are most similar (cosine similarity) to the "
        "selected user, averages their ratings for books the user hasn't read, and shrinks "
        "scores that rest on few ratings toward the overall average. "
        "In offline testing it beat a popularity baseline (Hit Rate@10: 0.198 vs 0.141)."
    )
