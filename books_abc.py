# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn import neighbors

# ================================
# Page Config (AI styled)
# ================================
st.set_page_config(
    page_title="AI Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# Custom CSS for AI look
st.markdown("""
    <style>
    body {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .stApp {
        background: linear-gradient(135deg, #0d1117, #161b22);
    }
    .title-ai {
        font-size: 42px;
        font-weight: 700;
        background: linear-gradient(90deg, #00ffcc, #0066ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-ai {
        font-size: 18px;
        color: #8b949e;
    }
    .stButton button {
        background: linear-gradient(90deg, #00ffcc, #0066ff);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 12px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ================================
# Load Dataset
# ================================
@st.cache_data
def load_data():
    df = pd.read_csv("books.csv", on_bad_lines="skip")
    df.columns = df.columns.str.strip()

    # Drop unnecessary cols
    for col in ['bookID', 'isbn', 'isbn13']:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # Extract year if available
    if "publication_date" in df.columns:
        df['year'] = df['publication_date'].astype(str).str.split('/')
        df['year'] = df['year'].apply(lambda x: x[2] if isinstance(x, list) and len(x) > 2 else np.nan)
        df = df.dropna(subset=['year'])
        df['year'] = df['year'].astype(int)

    # Create rating object
    def num_to_obj(x):
        if x > 0 and x <= 1: return "between 0 and 1"
        if x > 1 and x <= 2: return "between 1 and 2"
        if x > 2 and x <= 3: return "between 2 and 3"
        if x > 3 and x <= 4: return "between 3 and 4"
        if x > 4 and x <= 5: return "between 4 and 5"
        return "unknown"

    df['rating_obj'] = df["average_rating"].apply(num_to_obj)

    return df

df = load_data()

# ================================
# Feature Engineering (for book similarity)
# ================================
@st.cache_resource
def build_model(df):
    rating_df = pd.get_dummies(df['rating_obj'])
    language_df = pd.get_dummies(df['language_code'])

    features = pd.concat(
        [rating_df, language_df, df['average_rating'], df['ratings_count'], df['title']], axis=1
    )
    features.set_index('title', inplace=True)

    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    model = neighbors.NearestNeighbors(n_neighbors=6, algorithm='ball_tree', metric='euclidean')
    model.fit(features_scaled)
    dist, idlist = model.kneighbors(features_scaled)

    return model, idlist

model, idlist = build_model(df)

# ================================
# Recommendation Functions
# ================================
def recommend_books(book_name):
    book_list_name = []
    if book_name not in df['title'].values:
        return []
    book_id = df[df['title'] == book_name].index[0]
    for newid in idlist[book_id]:
        book_list_name.append(df.iloc[newid].title)
    return book_list_name[1:]  # skip first (same book)

def recommend_by_author(author_name):
    books = df[df['authors'] == author_name][['title', 'average_rating']]
    books = books.sort_values(by='average_rating', ascending=False).head(10)
    return books

def recommend_by_publisher(publisher_name):
    books = df[df['publisher'] == publisher_name][['title', 'average_rating']]
    books = books.sort_values(by='average_rating', ascending=False).head(10)
    return books

# ================================
# UI Layout
# ================================
st.markdown("<h1 class='title-ai'>📚 AI Book Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-ai'>Discover books by Title, Author, or Publisher</p>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔍 By Book", "✍️ By Author", "🏢 By Publisher", "📊 Insights"])

# By Book
with tab1:
    st.subheader("Book-to-Book Recommendations")
    search_title = st.text_input("Search for a Book")
    options = sorted(df['title'].unique())
    filtered = [t for t in options if search_title.lower() in t.lower()]
    book_name = st.selectbox("Select a Book", filtered if filtered else options)

    if st.button("Recommend Similar Books"):
        recs = recommend_books(book_name)
        if recs:
            st.success(f"📖 Because you liked **{book_name}**, you may also enjoy:")
            for i, r in enumerate(recs, start=1):
                st.write(f"**{i}. {r}**")
        else:
            st.warning("No recommendations found. Try another book.")

# By Author
with tab2:
    st.subheader("Recommendations by Author")
    search_author = st.text_input("Search Author")
    author_options = sorted(df['authors'].dropna().unique())
    filtered_authors = [a for a in author_options if search_author.lower() in a.lower()]
    author_name = st.selectbox("Select Author", filtered_authors if filtered_authors else author_options)

    if st.button("Show Author's Top Books"):
        books = recommend_by_author(author_name)
        if not books.empty:
            st.success(f"📖 Top Books by **{author_name}**")
            st.table(books)
        else:
            st.warning("No books found for this author.")

# By Publisher
with tab3:
    st.subheader("Recommendations by Publisher")
    search_pub = st.text_input("Search Publisher")
    pub_options = sorted(df['publisher'].dropna().unique())
    filtered_pubs = [p for p in pub_options if search_pub.lower() in p.lower()]
    publisher_name = st.selectbox("Select Publisher", filtered_pubs if filtered_pubs else pub_options)

    if st.button("Show Publisher's Top Books"):
        books = recommend_by_publisher(publisher_name)
        if not books.empty:
            st.success(f"📖 Top Books from **{publisher_name}**")
            st.table(books)
        else:
            st.warning("No books found for this publisher.")

# Insights
with tab4:
    st.subheader("Dataset Insights")
    col1, col2 = st.columns(2)

    with col1:
        st.write("### Top 10 Authors")
        top_authors = df['authors'].value_counts().head(10)
        st.bar_chart(top_authors)

    with col2:
        st.write("### Top Publishers")
        top_publishers = df['publisher'].value_counts().head(10)
        st.bar_chart(top_publishers)

    st.write("### Yearly Publications Trend")
    year_count = df.groupby("year")['title'].count()
    st.line_chart(year_count)
