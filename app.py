import streamlit as st
from algorithms import SentimentPipeline

st.set_page_config(page_title="Play Store NLP Sentiment Analyzer", layout="centered")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = SentimentPipeline()

pipeline = st.session_state.pipeline

st.title("Google Play Store NLP Sentiment Analyzer")
st.write("Scrape live app reviews and run a procedural NLP classification pipeline.")

# --- Section 1: Scrape & Train ---
st.subheader("1. Data Acquisition & Model Training")
url = st.text_input(
    "Google Play Store App Link",
    placeholder="https://play.google.com/store/apps/details?id=com.whatsapp",
)
custom_ignore = st.text_input(
    "Custom words to ignore (optional, comma-separated)",
    placeholder="chess, board, whatsapp",
)
review_count = st.slider(
    "Number of reviews to scrape",
    min_value=100,
    max_value=2000,
    value=500,
    step=100,
)
if st.button("Scrape Reviews & Train Model"):
    if not url.strip():
        st.error("Please enter a valid Google Play Store URL.")
    else:
        with st.spinner("Scraping reviews, preprocessing, and training Naive Bayes + LSA..."):
            try:
                pipeline.train(url.strip(), count=review_count, custom_ignore=custom_ignore)
                st.success(f"Model trained on {pipeline.review_count} reviews from {pipeline.app_id}.")
            except Exception as e:
                st.error(f"Error: {e}")

# --- Section 2: Corpus Insights & Live Analyzer ---
if pipeline.is_trained:
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Reviews Scraped", pipeline.review_count)
    col2.metric("Vocabulary Size", pipeline.vocab_size)
    col3.metric("Max Sequence Len", pipeline.max_len)
    with st.expander(f"View Scraped Reviews ({len(pipeline.raw_reviews)} raw inputs)", expanded=True):
        st.dataframe(
            pipeline.raw_reviews,
            use_container_width=True,
            hide_index=True,
            height=300,
        )

    # --- Procedural Analyzer ---
    st.subheader("2. Test Sentiment Classification")
    user_review = st.text_area(
        "Enter a review to analyze:",
        placeholder="Great app, smooth interface and very reliable.",
        height=100,
    )

    if st.button("Run NLP Pipeline"):
        if not user_review.strip():
            st.warning("Please type a review first.")
        else:
            res = pipeline.analyze(user_review)

            if res["prediction"] == "Positive":
                st.success(f"Prediction: Positive ({res['confidence']}% confidence | Pos: {res['pos_prob']}% | Neg: {res['neg_prob']}%)")
            else:
                st.error(f"Prediction: Negative ({res['confidence']}% confidence | Pos: {res['pos_prob']}% | Neg: {res['neg_prob']}%)")

            with st.expander("Step 1: RegEx Cleaning", expanded=True):
                st.code(res["steps"]["regex_cleaned"], language="text")

            with st.expander("Step 2: Keras Tokenization & Stop Word Removal", expanded=True):
                st.write(", ".join(res["steps"]["filtered_tokens"]) or "No tokens remaining")

            with st.expander("Step 3: POS Tagging & POS-Aware Lemmatization", expanded=True):
                lemma_display = [
                    f"{w} ({tag}) -> {lemma}"
                    for (w, tag), lemma in zip(res["steps"]["pos_tags"], res["steps"]["lemmatized"])
                ]
                st.write(" | ".join(lemma_display) or "None")

            with st.expander("Step 4: Keras Integer Encoding & Padding (First 20 Values)", expanded=True):
                st.code(str(res["keras_padded_preview"]), language="python")

            with st.expander("Step 5: Active TF-IDF Features (Unigrams & Bigrams)", expanded=True):
                if res["tfidf_features"]:
                    st.write(" | ".join(f"{term}: {score}" for term, score in res["tfidf_features"]))
                else:
                    st.write("No matching vocabulary features found.")

    # --- Corpus Visualizations ---
    st.divider()
    st.subheader("3. Scraped Corpus Insights")
    st.image(pipeline.wordcloud_img, caption=f"Word Cloud ({pipeline.app_id})", use_container_width=True)

    st.write("**LSA Topics (Truncated SVD):**")
    for idx, words in enumerate(pipeline.topics, start=1):
        st.write(f"- **Topic {idx}:** {', '.join(words)}")