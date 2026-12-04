import argparse

import httpx
import ollama

DEFAULT_MODEL = "llama3.2:3b"
SYSTEM_PROMPT = "You are a helpful assistant for a university student. Answer clearly and briefly."


def ask(model: str, messages: list[dict]) -> str:
    """Send the conversation to Ollama, print the answer as it streams, return it."""
    answer = ""
    stats = None
    for chunk in ollama.chat(model=model, messages=messages, stream=True):
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        answer += piece
        if chunk.get("done"):
            stats = chunk
    print()

    # Ollama reports token counts and durations (in nanoseconds) in the last chunk
    if stats and stats.get("eval_count") and stats.get("eval_duration"):
        tokens = stats["eval_count"]
        seconds = stats["eval_duration"] / 1e9
        load = (stats.get("load_duration") or 0) / 1e9
        print(f"[{tokens} tokens in {seconds:.1f} s = {tokens / seconds:.1f} tokens/s, "
              f"model load {load:.1f} s]")
    return answer


def main():
    parser = argparse.ArgumentParser(description="Chat with a local LLM via Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", help="Ask one question and exit")
    args = parser.parse_args()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    try:
        if args.prompt:
            messages.append({"role": "user", "content": args.prompt})
            ask(args.model, messages)
            return

        print(f"Chatting with {args.model}. Type 'exit' to quit.\n")
        while True:
            user_text = input("You: ").strip()
            if user_text.lower() in {"exit", "quit"}:
                break
            if not user_text:
                continue
            messages.append({"role": "user", "content": user_text})
            print("LLM: ", end="")
            answer = ask(args.model, messages)
            # Keep the answer in the history so the model remembers the conversation
            messages.append({"role": "assistant", "content": answer})
    except ollama.ResponseError as e:
        raise SystemExit(f"Ollama error: {e.error}\nDid you run: ollama pull {args.model}")
    except (ConnectionError, httpx.ConnectError):
        raise SystemExit("Cannot reach Ollama. Is it installed and running? (ollama serve)")


if __name__ == "__main__":
    main()
