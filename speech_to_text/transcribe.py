import argparse
import time

import librosa
import torch
from transformers import pipeline

DEFAULT_MODEL = "openai/whisper-base"   # 74M parameters, good speed on a CPU
SAMPLE_RATE = 16_000                    # Whisper was trained on 16 kHz audio


def get_device_and_dtype():
    """Use the GPU with half precision if possible, otherwise the CPU."""
    if torch.cuda.is_available():
        return 0, torch.float16
    return -1, torch.float32


def load_audio(path: str):
    """Read any common audio file (wav, mp3, flac, ogg) as 16 kHz mono floats."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = (substitutions + deletions + insertions) / words in reference.

    Computed with the classic edit-distance (Levenshtein) table over words.
    """
    clean = lambda s: "".join(c for c in s.lower() if c.isalnum() or c.isspace()).split()
    ref, hyp = clean(reference), clean(hypothesis)
    # d[i][j] = edits needed to turn the first i ref words into the first j hyp words
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,         # deletion
                          d[i][j - 1] + 1,         # insertion
                          d[i - 1][j - 1] + cost)  # substitution or match
    return d[len(ref)][len(hyp)] / max(len(ref), 1)


def main():
    parser = argparse.ArgumentParser(description="Transcribe speech with Whisper")
    parser.add_argument("audio", help="Path to an audio file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="e.g. openai/whisper-tiny, -small")
    parser.add_argument("--language", default=None, help="e.g. english, turkish (default: auto-detect)")
    parser.add_argument("--reference", default=None, help="Correct transcript, to compute WER")
    args = parser.parse_args()

    device, dtype = get_device_and_dtype()
    print(f"Loading {args.model} on {'GPU' if device == 0 else 'CPU'} ...")
    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model,
        device=device,
        dtype=dtype,
        chunk_length_s=30,   # Whisper listens to 30 s windows; longer audio is split
    )

    audio = load_audio(args.audio)
    duration = len(audio) / SAMPLE_RATE

    generate_kwargs = {"task": "transcribe"}
    if args.language:
        generate_kwargs["language"] = args.language

    start = time.perf_counter()
    result = asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
                 generate_kwargs=generate_kwargs)
    elapsed = time.perf_counter() - start

    text = result["text"].strip()
    print("\nTranscript:\n" + text)
    # Real-time factor: below 1.0 means faster than the audio plays
    print(f"\nAudio {duration:.1f} s, processed in {elapsed:.1f} s "
          f"(real-time factor {elapsed / duration:.2f})")
    if args.reference:
        print(f"Word error rate: {word_error_rate(args.reference, text):.1%}")


if __name__ == "__main__":
    main()
