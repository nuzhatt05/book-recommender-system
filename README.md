# 📚 Book Recommendation System

User-based collaborative filtering recommender built on the Book-Crossing dataset, with a Streamlit app that shows book covers.


## Overview
- **Data:** 271,360 books, 1,149,780 ratings. Source: [add dataset link]. CSVs are not included because of their size; place them in a `data/` folder to rerun the notebook.
- **Approach:** explicit ratings only → active users and books → user-item matrix (1,158 users × 1,720 books) → cosine similarity → recommendations from the 20 most similar users

## Method
1. Ratings of 0 (read but not rated) are removed, since they are not real ratings.
2. Only users with ≥50 ratings and books with ≥10 ratings are kept.
3. For each book, the app averages ratings only from similar users who actually rated it, and shrinks scores with few raters toward the global mean so a single 10/10 can't dominate.
4. Books the user already rated are excluded.

## Evaluation
20% of each user's ratings were hidden. A hit is a hidden book rated ≥7 appearing in the top 10.

| Model | Hit Rate@10 | Precision@10 |
|---|---|---|
| User-based CF | 0.198 | 0.025 |
| Popularity baseline | 0.141 | 0.016 |

Evaluated on 1,106 users. Absolute values are low, which is typical for sparse rating data. The comparison with the baseline is what matters.

## Run Locally
```bash
git clone https://github.com/[your-username]/book-recommender-system.git
cd book-recommender-system
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
Python, Pandas, NumPy, scikit-learn, Streamlit

## Limitations
Only works for users in the matrix (no cold-start handling). Some cover images from the source data are missing.
