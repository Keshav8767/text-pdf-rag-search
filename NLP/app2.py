import io
import os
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
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split


st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
)


# Download NLTK stopwords only when they are not already available.
@st.cache_resource
def get_stop_words():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


# Text preprocessing function from the notebook.
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # preserve_line=True avoids needing the separate Punkt tokenizer data.
    tokens = word_tokenize(text, preserve_line=True)
    stop_words = get_stop_words()
    tokens = [token for token in tokens if token not in stop_words]

    return " ".join(tokens)


# Train the model once for each dataset. Streamlit caches the result.
@st.cache_resource(show_spinner="Preprocessing reviews and training the model...")
def train_model(csv_bytes):
    df = pd.read_csv(io.BytesIO(csv_bytes))

    required_columns = {"review", "sentiment"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            "The CSV must contain two columns named 'review' and 'sentiment'."
        )

    df = df[["review", "sentiment"]].dropna().copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["sentiment"].isin(["positive", "negative"])]

    if df.empty or df["sentiment"].nunique() != 2:
        raise ValueError(
            "The dataset must contain both positive and negative sentiment reviews."
        )

    df["cleaned_review"] = df["review"].apply(preprocess_text)

    # Convert text into binary Bag-of-Words features.
    vectorizer = CountVectorizer(binary=True)
    X = vectorizer.fit_transform(df["cleaned_review"])
    y = df["sentiment"].map({"positive": 1, "negative": 0})

    # Split the dataset into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Logistic Regression.
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate the model.
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return df, vectorizer, model, accuracy, report, matrix


# -------------------- Streamlit UI --------------------
st.title("🎬 Movie Review Sentiment Analysis")
st.write(
    "Upload movie reviews, train a Logistic Regression model, and predict "
    "whether a review expresses a positive or negative sentiment."
)

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload IMDB Dataset.csv", type=["csv"]
)

# Use the uploaded CSV, or automatically use the notebook's original filename.
if uploaded_file is not None:
    csv_bytes = uploaded_file.getvalue()
    dataset_name = uploaded_file.name
elif os.path.exists("IMDB Dataset.csv"):
    with open("IMDB Dataset.csv", "rb") as file:
        csv_bytes = file.read()
    dataset_name = "IMDB Dataset.csv"
else:
    csv_bytes = None
    dataset_name = None

if csv_bytes is None:
    st.info(
        "Upload your **IMDB Dataset.csv** file using the sidebar. "
        "The CSV must have `review` and `sentiment` columns."
    )
    st.stop()

st.caption(f"Dataset selected: **{dataset_name}**")

# Clear the previously trained model when a different dataset is selected.
import hashlib

data_key = hashlib.md5(csv_bytes).hexdigest()
if st.session_state.get("data_key") != data_key:
    st.session_state.pop("model_bundle", None)
    st.session_state["data_key"] = data_key

if st.button("Train Model", type="primary"):
    try:
        st.session_state["model_bundle"] = train_model(csv_bytes)
    except Exception as error:
        st.error(f"Could not train the model: {error}")

if "model_bundle" not in st.session_state:
    st.warning("Click **Train Model** to preprocess the dataset and train the model.")
    st.stop()


df, vectorizer, model, accuracy, report, matrix = st.session_state["model_bundle"]

st.subheader("Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews", f"{len(df):,}")
col2.metric("Unique Words", f"{len(vectorizer.get_feature_names_out()):,}")
col3.metric("Model Accuracy", f"{accuracy:.2f}%")

with st.expander("View first five reviews"):
    st.dataframe(df[["review", "sentiment", "cleaned_review"]].head(), use_container_width=True)

st.subheader("Model Evaluation")
left, right = st.columns(2)

with left:
    st.markdown("**Classification Report**")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

with right:
    st.markdown("**Confusion Matrix**")
    fig, ax = plt.subplots()
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Negative", "Positive"],
    )
    display.plot(ax=ax, colorbar=False)
    ax.set_title("Actual vs Predicted Sentiment")
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.subheader("Try Your Own Review")
review_text = st.text_area(
    "Enter a movie review:",
    placeholder="Example: This movie was amazing. The acting and story were excellent!",
    height=130,
)

if st.button("Predict Sentiment"):
    if not review_text.strip():
        st.warning("Please enter a movie review first.")
    else:
        cleaned_review = preprocess_text(review_text)
        review_vector = vectorizer.transform([cleaned_review])
        prediction = model.predict(review_vector)[0]

        if prediction == 1:
            st.success("Predicted Sentiment: Positive 😊")
        else:
            st.error("Predicted Sentiment: Negative 😞")
