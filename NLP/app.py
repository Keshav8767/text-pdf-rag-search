import re

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="IMDB Sentiment Analysis", page_icon="🎬", layout="centered")

DEFAULT_DATASET = "IMDB Dataset.csv"


# ---------------------------------------------------------------- NLTK setup
@st.cache_resource(show_spinner="Downloading NLTK data...")
def setup_nltk():
    for pkg in ("stopwords", "punkt", "punkt_tab", "wordnet"):
        nltk.download(pkg, quiet=True)
    return set(stopwords.words("english"))


STOP_WORDS = setup_nltk()


# ------------------------------------------------------------- Preprocessing
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)          # strip HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)    # strip special chars and digits
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


# ------------------------------------------------------------ Data & training
@st.cache_data(show_spinner="Loading dataset...")
def load_data(uploaded_bytes, path):
    if uploaded_bytes is not None:
        import io
        return pd.read_csv(io.BytesIO(uploaded_bytes))
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Preprocessing reviews and training the model. This can take a few minutes the first time...")
def train_model(df: pd.DataFrame):
    df = df.copy()
    df["cleaned_review"] = df["review"].apply(preprocess_text)

    vectorizer = CountVectorizer(binary=True)
    X = vectorizer.fit_transform(df["cleaned_review"])
    y = df["sentiment"].apply(lambda s: 1 if s == "positive" else 0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(
            y_test, y_pred, target_names=["Negative", "Positive"], output_dict=True
        ),
        "confusion": confusion_matrix(y_test, y_pred),
        "n_train": X_train.shape[0],
        "n_test": X_test.shape[0],
        "n_features": X.shape[1],
    }
    return model, vectorizer, metrics


def predict_sentiment(text: str, model, vectorizer):
    cleaned = preprocess_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    return int(pred), float(proba[1]), cleaned


# ------------------------------------------------------------------------ UI
st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.caption("Bag-of-words + Logistic Regression, trained on the IMDB 50K reviews dataset.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload IMDB Dataset.csv", type="csv")
    path = st.text_input("...or path to CSV", value=DEFAULT_DATASET)
    st.caption("The CSV needs `review` and `sentiment` columns.")

try:
    df = load_data(uploaded.getvalue() if uploaded else None, path)
except FileNotFoundError:
    st.warning(
        f"Couldn't find `{path}`. Upload the IMDB dataset in the sidebar "
        "or fix the file path to get started."
    )
    st.stop()

if not {"review", "sentiment"}.issubset(df.columns):
    st.error("The CSV must contain `review` and `sentiment` columns.")
    st.stop()

model, vectorizer, metrics = train_model(df)

tab_predict, tab_perf, tab_data = st.tabs(["🔮 Predict", "📊 Model performance", "🗂 Data"])

# --- Predict tab
with tab_predict:
    review = st.text_area(
        "Enter a movie review",
        placeholder="This movie is really good...",
        height=150,
    )

    col1, col2 = st.columns(2)
    examples = {
        "Try a negative example": "This movie is really bad",
        "Try a positive example": "This movie is really good",
    }
    for col, (label, text) in zip((col1, col2), examples.items()):
        if col.button(label, use_container_width=True):
            review = text

    if review.strip():
        label, prob_pos, cleaned = predict_sentiment(review, model, vectorizer)
        if label == 1:
            st.success("Predicted sentiment: **Positive 😊**")
        else:
            st.error("Predicted sentiment: **Negative 😒**")

        st.progress(prob_pos, text=f"Probability positive: {prob_pos:.1%}")
        with st.expander("Preprocessed text"):
            st.write(cleaned or "(empty after preprocessing)")
    else:
        st.info("Type a review above (or click an example) to see the prediction.")

# --- Performance tab
with tab_perf:
    st.metric("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")

    c1, c2, c3 = st.columns(3)
    c1.metric("Training samples", f"{metrics['n_train']:,}")
    c2.metric("Test samples", f"{metrics['n_test']:,}")
    c3.metric("Vocabulary size", f"{metrics['n_features']:,}")

    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    cm = metrics["confusion"]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    st.pyplot(fig)

    st.subheader("Classification report")
    st.dataframe(pd.DataFrame(metrics["report"]).T.round(3))

# --- Data tab
with tab_data:
    st.write(f"**{len(df):,}** reviews")
    st.bar_chart(df["sentiment"].value_counts())
    st.dataframe(df.head(50), use_container_width=True)
