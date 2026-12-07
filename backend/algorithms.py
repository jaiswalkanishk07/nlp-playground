import re
import io
import base64
import requests
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud
from tensorflow.keras.preprocessing.text import text_to_word_sequence, Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD

for pkg in ["stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

SCRAPE_URL = "https://fastidious-smakager-81bc66.netlify.app/"

STOP_WORDS = set(stopwords.words("english")) - {
    "not", "no", "nor", "never", "don't", "doesn't", "didn't", "isn't", "can't", "won't"
}
LEMMATIZER = WordNetLemmatizer()


def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_steps(text):
    # 1. RegEx Cleaning
    regex_cleaned = re.sub(r"[^a-zA-Z'\s]", " ", text)
    regex_cleaned = re.sub(r"\s+", " ", regex_cleaned).strip()

    # 2. Keras Tokenization (lowercases & preserves contractions)
    tokens = text_to_word_sequence(regex_cleaned)

    # 3. Stop word & short word filtering
    filtered = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]

    # 4. POS Tagging & POS-Aware Lemmatization
    pos_tags = nltk.pos_tag(filtered)
    lemmatized = [LEMMATIZER.lemmatize(w, get_wordnet_pos(tag)) for w, tag in pos_tags]

    return {
        "regex_cleaned": regex_cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered,
        "pos_tags": [[w, tag] for w, tag in pos_tags],
        "lemmatized": lemmatized,
        "cleaned_text": " ".join(lemmatized),
    }


class SentimentPipeline:
    def __init__(self):
        self.keras_tokenizer = Tokenizer(oov_token="<OOV>")
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2))
        self.model = MultinomialNB(alpha=0.1, fit_prior=False)
        self.max_len = 0
        self.review_count = 0
        self.vocab_size = 0
        self.topics = []
        self.wordcloud_b64 = ""
        self.train()

    def scrape_reviews(self):
        res = requests.get(SCRAPE_URL, timeout=10)
        soup = BeautifulSoup(res.text, "html.parser")
        cards = soup.find_all("div", class_="review-card")

        texts, labels = [], []
        for card in cards:
            title = card.find("h3", class_="review-title").text.strip()
            body = card.find("p", class_="review-body").text.strip()
            rating = float(card.find("span", class_="rating").text.strip())
            texts.append(f"{title}. {body}")
            labels.append(1 if rating >= 4.0 else 0)
        return texts, labels

    def generate_wordcloud_b64(self, cleaned_corpus):
        all_words = " ".join(cleaned_corpus)
        wc = WordCloud(width=800, height=350, background_color="white", max_words=60).generate(all_words)
        buf = io.BytesIO()
        wc.to_image().save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def train(self):
        texts, labels = self.scrape_reviews()
        cleaned_corpus = [preprocess_steps(t)["cleaned_text"] for t in texts]

        # Keras Integer Encoding & Padding
        self.keras_tokenizer.fit_on_texts(cleaned_corpus)
        encoded = self.keras_tokenizer.texts_to_sequences(cleaned_corpus)
        self.max_len = max(len(seq) for seq in encoded)
        self.vocab_size = len(self.keras_tokenizer.word_index)
        self.review_count = len(texts)

        # Word Cloud image
        self.wordcloud_b64 = self.generate_wordcloud_b64(cleaned_corpus)

        # TF-IDF (Unigrams + Bigrams) & Naïve Bayes
        X = self.tfidf.fit_transform(cleaned_corpus)
        self.model.fit(X, labels)

        # LSA Topic Modeling (Truncated SVD)
        lsa = TruncatedSVD(n_components=2, random_state=42)
        lsa.fit(X)
        terms = self.tfidf.get_feature_names_out()
        self.topics = [
            [terms[idx] for idx in comp.argsort()[-6:][::-1]]
            for comp in lsa.components_
        ]

    def analyze(self, text):
        steps = preprocess_steps(text)

        # Keras Integer Encoding + Padding for the input review
        seq = self.keras_tokenizer.texts_to_sequences([steps["cleaned_text"]])
        padded = pad_sequences(seq, maxlen=self.max_len, padding="post")[0].tolist()

        # TF-IDF Vectorization
        vec = self.tfidf.transform([steps["cleaned_text"]])
        feature_names = self.tfidf.get_feature_names_out()
        row = vec.toarray()[0]
        active_features = sorted(
            [(feature_names[i], round(float(val), 4)) for i, val in enumerate(row) if val > 0],
            key=lambda x: x[1],
            reverse=True,
        )[:10]

        # Naïve Bayes Prediction
        pred = int(self.model.predict(vec)[0])
        probs = self.model.predict_proba(vec)[0]

        return {
            "steps": steps,
            "keras_encoded": seq[0],
            "keras_padded_preview": padded[:20],
            "tfidf_features": [{"term": t, "score": s} for t, s in active_features],
            "prediction": "Positive" if pred == 1 else "Negative",
            "confidence": round(float(probs[pred]) * 100, 1),
            "probabilities": {
                "negative": round(float(probs[0]) * 100, 1),
                "positive": round(float(probs[1]) * 100, 1),
            },
        }