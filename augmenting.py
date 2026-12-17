"""SDOH note augmentation.

Rewrites (mimic mode) or extends (pmc mode) clinical notes so that they carry a
given SDOH label, using an OpenAI chat model through LangChain.

Example:
    python augmenting.py --input raw_notes/pmc/t2_MaterialHardship.csv \
        --output augmented/pmc/t2_MaterialHardship.csv \
        --label t2_MaterialHardship --mode pmc
"""
import argparse
import json
import os
import time
from typing import Optional

import dotenv
import pandas as pd
from json_repair import repair_json
from langchain_openai import ChatOpenAI

from prompts import SDOHPrompts


def build_langfuse_handler(public_key=None, secret_key=None, host=None):
    """Return a Langfuse callback handler if keys are configured, else None."""
    public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        return None
    from langfuse.callback import CallbackHandler

    return CallbackHandler(
        public_key=public_key,
        secret_key=secret_key,
        host=host or os.getenv("LANGFUSE_HOST"),
    )


class SDOHAugmenter:
    """Augments clinical notes with SDOH content for a given label."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        definitions_path: str = "definition.json",
        temperature: float = 1.0,
        max_retries: int = 3,
        openai_api_key: Optional[str] = None,
        langfuse_public_key: Optional[str] = None,
        langfuse_secret_key: Optional[str] = None,
        langfuse_host: Optional[str] = None,
    ):
        """
        Args:
            model_name: OpenAI chat model name, e.g. "gpt-4o-mini" or "gpt-4o".
            definitions_path: Path to the label definition JSON file.
            temperature: Sampling temperature. 1.0 gives more varied notes.
            max_retries: Attempts per note before giving up on it.
            openai_api_key: Falls back to OPENAI_API_KEY.
            langfuse_*: Optional tracing. Tracing is off when keys are missing.
        """
        dotenv.load_dotenv()
        with open(definitions_path, "r") as f:
            self.definitions = json.load(f)
        self.model = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=openai_api_key or os.getenv("OPENAI_API_KEY"),
        )
        self.max_retries = max_retries
        handler = build_langfuse_handler(langfuse_public_key, langfuse_secret_key, langfuse_host)
        self.callbacks = [handler] if handler else []
        self.prompts = SDOHPrompts()

    def augment_note(self, raw_notes: str, label: str, mode: str = "mimic") -> str:
        """Augment one note. mode is "mimic" (full rewrite) or "pmc" (insert 1-2 sentences)."""
        if label not in self.definitions:
            raise ValueError(f"Unknown label: {label}. Expected one of {list(self.definitions)}")
        messages = self.prompts.get_prompt(mode).format_messages(
            raw_notes=raw_notes,
            label=label,
            definition=self.definitions[label],
        )

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = self.model.invoke(messages, config={"callbacks": self.callbacks}).content.strip()
                if mode != "pmc":
                    return result
                parsed = json.loads(repair_json(result))
                if isinstance(parsed, dict) and parsed.get("augmented_note"):
                    return parsed["augmented_note"]
                last_error = ValueError(f"No 'augmented_note' in model output: {result[:200]}")
            except Exception as e:  # network / rate limit / parsing
                last_error = e
            time.sleep(2 ** attempt)
        raise RuntimeError(f"Augmentation failed after {self.max_retries} attempts: {last_error}")


def process_csv_file(
    input_file: str,
    output_file: str,
    label: str,
    mode: str = "mimic",
    note_column: str = "note",
    batch_size: int = 100,
    augmenter: Optional[SDOHAugmenter] = None,
):
    """
    Augment every row of a CSV and append results to output_file in batches.

    Rows that still fail after retries get an empty augmented_note and the error
    text in augment_error, so one bad call does not drop the whole batch.
    """
    augmenter = augmenter or SDOHAugmenter()
    df = pd.read_csv(input_file)
    total = len(df)
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    for start in range(0, total, batch_size):
        batch = df.iloc[start:start + batch_size].copy()
        augmented, errors = [], []
        for note in batch[note_column]:
            try:
                augmented.append(augmenter.augment_note(note, label, mode))
                errors.append("")
            except Exception as e:
                augmented.append("")
                errors.append(str(e))
        batch["augmented_note"] = augmented
        batch["augment_error"] = errors
        batch.to_csv(output_file, mode="w" if start == 0 else "a", header=start == 0, index=False)
        print(f"Processed {min(start + batch_size, total)}/{total} records")


def main():
    parser = argparse.ArgumentParser(description="Augment clinical notes with SDOH content.")
    parser.add_argument("--input", help="Input CSV. Omit to run a single built-in example.")
    parser.add_argument("--output", help="Output CSV (required with --input).")
    parser.add_argument("--label", default="t2_MaterialHardship", help="A key of definition.json.")
    parser.add_argument("--mode", choices=["mimic", "pmc"], default="pmc")
    parser.add_argument("--note-column", default="note", help="Column holding the raw note text.")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    augmenter = SDOHAugmenter(model_name=args.model)

    if args.input:
        if not args.output:
            parser.error("--output is required with --input")
        process_csv_file(args.input, args.output, args.label, args.mode,
                         args.note_column, args.batch_size, augmenter)
        return

    test_note = (
        "Patient reports significant financial strain due to recent job loss. "
        "Unable to afford basic household items and has been relying on food banks."
    )
    print("=== Original Note ===\n" + test_note)
    print("\n=== Augmented Note ===\n" + augmenter.augment_note(test_note, args.label, args.mode))


if __name__ == "__main__":
    main()
