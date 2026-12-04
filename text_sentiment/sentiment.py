import argparse
import time

import torch
from transformers import pipeline

# A DistilBERT model fine-tuned on the SST-2 movie review dataset.
# It answers POSITIVE or NEGATIVE for English text.
DEFAULT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


def get_device() -> int:
    """Return 0 (first GPU) if CUDA is available, otherwise -1 (CPU)."""
    return 0 if torch.cuda.is_available() else -1


class SentimentAnalyzer:
    """Loads the model once and classifies any number of texts."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=get_device(),
        )

    def analyze(self, texts: list[str]) -> list[dict]:
        """Return one {"text", "label", "score"} dict per input text."""
        # truncation=True cuts texts longer than the model limit (512 tokens)
        predictions = self.classifier(texts, truncation=True)
        return [
            {"text": text, "label": p["label"], "score": round(p["score"], 4)}
            for text, p in zip(texts, predictions)
        ]


def main():
    parser = argparse.ArgumentParser(description="Sentiment analysis of English text")
    parser.add_argument("text", nargs="*", help="One or more texts to analyze")
    parser.add_argument("--file", help="Text file with one text per line")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model name")
    args = parser.parse_args()

    texts = list(args.text)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    if not texts:
        parser.error("give some text or use --file")

    print(f"Loading {args.model} ...")
    analyzer = SentimentAnalyzer(args.model)

    start = time.perf_counter()
    results = analyzer.analyze(texts)
    elapsed = time.perf_counter() - start

    for r in results:
        print(f"{r['label']:<9} {r['score']:.3f}  {r['text']}")
    print(f"\n{len(texts)} texts in {elapsed:.2f} s "
          f"({elapsed / len(texts) * 1000:.0f} ms per text)")


if __name__ == "__main__":
    main()
