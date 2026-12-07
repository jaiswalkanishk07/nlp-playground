from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from algorithms import SentimentPipeline

app = FastAPI(title="MacBook Neo NLP Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SentimentPipeline()


class ReviewInput(BaseModel):
    text: str


@app.get("/status")
def get_status():
    return {
        "status": "ready",
        "reviews_scraped": pipeline.review_count,
        "vocab_size": pipeline.vocab_size,
        "max_len": pipeline.max_len,
        "lsa_topics": pipeline.topics,
        "wordcloud_b64": pipeline.wordcloud_b64,
    }


@app.post("/analyze")
def analyze_review(payload: ReviewInput):
    return pipeline.analyze(payload.text)