import argparse
import csv
import time

from sentiment import DEFAULT_MODEL, SentimentAnalyzer


def compute_metrics(true_labels, predicted_labels, positive="POSITIVE"):
    pairs = list(zip(true_labels, predicted_labels))
    tp = sum(1 for t, p in pairs if t == positive and p == positive)
    tn = sum(1 for t, p in pairs if t != positive and p != positive)
    fp = sum(1 for t, p in pairs if t != positive and p == positive)
    fn = sum(1 for t, p in pairs if t == positive and p != positive)

    accuracy = (tp + tn) / len(pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the sentiment model")
    parser.add_argument("--data", default="samples/labeled.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [r["text"] for r in rows]
    true_labels = [r["label"].strip().upper() for r in rows]

    analyzer = SentimentAnalyzer(args.model)
    start = time.perf_counter()
    predicted = [r["label"] for r in analyzer.analyze(texts)]
    elapsed = time.perf_counter() - start

    m = compute_metrics(true_labels, predicted)
    print(f"Examples:  {len(texts)}")
    print(f"Accuracy:  {m['accuracy']:.3f}")
    print(f"Precision: {m['precision']:.3f}")
    print(f"Recall:    {m['recall']:.3f}")
    print(f"F1 score:  {m['f1']:.3f}")
    print(f"Confusion: TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}")
    print(f"Speed:     {elapsed / len(texts) * 1000:.0f} ms per text")

    print("\nMistakes:")
    for text, t, p in zip(texts, true_labels, predicted):
        if t != p:
            print(f"  expected {t}, got {p}: {text}")


if __name__ == "__main__":
    main()
