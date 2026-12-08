import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud
from google_play_scraper import reviews, Sort
from tensorflow.keras.preprocessing.text import text_to_word_sequence, Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import TruncatedSVD

for pkg in ["stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

DOMAIN_STOP_WORDS = {"app", "application", "game", "play", "phone", "mobile", "android"}
NEGATION_WORDS = {"not", "no", "nor", "never", "don't", "doesn't", "didn't", "isn't", "can't", "won't"}
BASE_STOP_WORDS = (set(stopwords.words("english")) | DOMAIN_STOP_WORDS) - NEGATION_WORDS

LEMMATIZER = WordNetLemmatizer()


def extract_app_id(url: str) -> str:
    match = re.search(r"id=([a-zA-Z0-9._]+)", url)
    if not match:
        raise ValueError("Invalid Google Play Store URL. Must contain '?id=...'")
    return match.group(1)


def get_wordnet_pos(tag: str):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_steps(text: str, extra_stop_words: set = None) -> dict:
    active_stop_words = BASE_STOP_WORDS | (extra_stop_words or set())

    # 1. RegEx Cleaning
    regex_cleaned = re.sub(r"[^a-zA-Z'\s]", " ", text)
    regex_cleaned = re.sub(r"\s+", " ", regex_cleaned).strip()

    # 2. Keras Tokenization (lowercases & preserves contractions)
    tokens = text_to_word_sequence(regex_cleaned)

    # 3. Stop word & short word filtering
    filtered = [w for w in tokens if w not in active_stop_words and len(w) > 2]

    # 4. POS Tagging & POS-Aware Lemmatization
    pos_tags = nltk.pos_tag(filtered)
    lemmatized = [LEMMATIZER.lemmatize(w, get_wordnet_pos(tag)) for w, tag in pos_tags]

    return {
        "regex_cleaned": regex_cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered,
        "pos_tags": pos_tags,
        "lemmatized": lemmatized,
        "cleaned_text": " ".join(lemmatized),
    }


class SentimentPipeline:
    def __init__(self):
        self.is_trained = False
        self.app_id = ""
        self.max_len = 0
        self.review_count = 0
        self.vocab_size = 0
        self.topics = []
        self.wordcloud_img = None
        self.keras_tokenizer = None
        self.tfidf = None
        self.model = None
        self.custom_stop_words = set()
        self.raw_reviews = []

    def scrape_reviews(self, url: str, count: int = 200):
        self.app_id = extract_app_id(url)
        result, _ = reviews(
            self.app_id,
            lang="en",
            country="in",
            sort=Sort.NEWEST,
            count=count,
        )

        texts, labels, raw_rows = [], [], []
        for r in result:
            content = r.get("content")
            score = r.get("score")
            if content and score is not None:
                # Strip emojis / non-ASCII characters and clean extra spaces
                content = content.encode("ascii", "ignore").decode("ascii")
                content = re.sub(r"\s+", " ", content).strip()

                # Skip reviews that were only emojis
                if not content:
                    continue

                label = 1 if score >= 4 else 0
                texts.append(content)
                labels.append(label)
                raw_rows.append({
                    "Rating": score,
                    "Label": "Positive" if label == 1 else "Negative",
                    "Review": content,
                })

        if len(texts) < 5:
            raise ValueError("Not enough English reviews found for this app.")
        self.raw_reviews = raw_rows
        return texts, labels

    def train(self, url: str, count: int = 200, custom_ignore: str = ""):
        self.custom_stop_words = {
            w.strip().lower() for w in custom_ignore.split(",") if w.strip()
        }

        texts, labels = self.scrape_reviews(url, count=count)
        cleaned_corpus = [
            preprocess_steps(t, self.custom_stop_words)["cleaned_text"] for t in texts
        ]

        # Keras Integer Encoding & Padding
        self.keras_tokenizer = Tokenizer(oov_token="<OOV>")
        self.keras_tokenizer.fit_on_texts(cleaned_corpus)
        encoded = self.keras_tokenizer.texts_to_sequences(cleaned_corpus)
        self.max_len = max((len(seq) for seq in encoded), default=1)
        self.vocab_size = len(self.keras_tokenizer.word_index)
        self.review_count = len(texts)

        # Word Cloud Image
        all_words = " ".join(cleaned_corpus)
        self.wordcloud_img = WordCloud(
            width=800, height=350, background_color="white", max_words=60
        ).generate(all_words).to_image()

        # TF-IDF (Unigrams + Bigrams, ignoring words in >80% of reviews)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_df=0.8)
        X = self.tfidf.fit_transform(cleaned_corpus)

        self.model = MultinomialNB(alpha=0.1, fit_prior=False)
        self.model.fit(X, labels)

        # LSA Topic Modeling (Truncated SVD)
        n_topics = min(2, X.shape[1])
        lsa = TruncatedSVD(n_components=n_topics, random_state=42)
        lsa.fit(X)
        terms = self.tfidf.get_feature_names_out()
        self.topics = [
            [terms[idx] for idx in comp.argsort()[-6:][::-1]]
            for comp in lsa.components_
        ]
        self.is_trained = True

    def analyze(self, text: str) -> dict:
        steps = preprocess_steps(text, self.custom_stop_words)

        # Keras Integer Encoding + Padding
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

        # Naive Bayes Prediction
        pred = int(self.model.predict(vec)[0])
        probs = self.model.predict_proba(vec)[0]

        return {
            "steps": steps,
            "keras_padded_preview": padded[:20],
            "tfidf_features": active_features,
            "prediction": "Positive" if pred == 1 else "Negative",
            "confidence": round(float(probs[pred]) * 100, 1),
            "pos_prob": round(float(probs[1]) * 100, 1),
            "neg_prob": round(float(probs[0]) * 100, 1),
        }