"""Refine an SDOH label definition from expert feedback on misclassified cases."""
import json
import os
from typing import Dict, List, Optional

import dotenv
from json_repair import repair_json
from langchain_openai import ChatOpenAI

from augmenting import build_langfuse_handler
from prompts import SDOHPrompts


class DefinitionOptimizer:
    """Optimizes SDOH definitions based on expert feedback."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        definitions_path: str = "definition.json",
        openai_api_key: Optional[str] = None,
        langfuse_public_key: Optional[str] = None,
        langfuse_secret_key: Optional[str] = None,
        langfuse_host: Optional[str] = None,
    ):
        """
        Args:
            model_name: OpenAI chat model name, e.g. "gpt-4o-mini" or "gpt-4o".
            definitions_path: Path to the label definition JSON file.
            openai_api_key: Falls back to OPENAI_API_KEY.
            langfuse_*: Optional tracing. Tracing is off when keys are missing.
        """
        dotenv.load_dotenv()
        with open(definitions_path, "r") as f:
            self.definitions = json.load(f)
        self.model = ChatOpenAI(
            model=model_name,
            temperature=0,  # deterministic output for definition edits
            api_key=openai_api_key or os.getenv("OPENAI_API_KEY"),
        )
        handler = build_langfuse_handler(langfuse_public_key, langfuse_secret_key, langfuse_host)
        self.callbacks = [handler] if handler else []
        self.prompts = SDOHPrompts()

    @staticmethod
    def format_feedback_cases(feedback_cases: List[Dict[str, str]]) -> str:
        """Format cases with keys note / label / feedback into prompt text."""
        return "\n".join(
            f"Case {i}:\nNote: {c['note']}\nLabel: {c['label']}\nExpert Feedback: {c['feedback']}\n"
            for i, c in enumerate(feedback_cases, 1)
        )

    def optimize_definition(self, label: str, feedback_cases: List[Dict[str, str]]) -> Dict[str, str]:
        """Return {"optimized_definition": ..., "explanation": ...} for one label."""
        if label not in self.definitions:
            raise ValueError(f"Unknown label: {label}")

        messages = self.prompts.get_prompt("optimize").format_messages(
            current_definition=self.definitions[label],
            feedback_cases=self.format_feedback_cases(feedback_cases),
        )
        result = self.model.invoke(messages, config={"callbacks": self.callbacks}).content.strip()

        parsed = json.loads(repair_json(result))
        if not isinstance(parsed, dict) or "optimized_definition" not in parsed:
            raise ValueError(f"Unexpected model output: {result[:500]}")
        parsed.setdefault("explanation", "")
        return parsed


def main():
    optimizer = DefinitionOptimizer(model_name="gpt-4o-mini")

    feedback_cases = [
        {
            "note": "Patient lives in a small apartment with poor ventilation and broken heating.",
            "label": "t1_InadequateHousing",
            "feedback": "False, The model missed identifying this as inadequate housing despite clear indicators of heating and ventilation issues.",
        },
        {
            "note": "Patient's residence has multiple maintenance issues including leaky roof and faulty wiring.",
            "label": "t1_InadequateHousing",
            "feedback": "False, The model should have recognized these maintenance problems as signs of inadequate housing.",
        },
    ]

    result = optimizer.optimize_definition("t1_InadequateHousing", feedback_cases)
    print("=== Original Definition ===\n" + optimizer.definitions["t1_InadequateHousing"])
    print("\n=== Optimized Definition ===\n" + result["optimized_definition"])
    print("\n=== Explanation of Changes ===\n" + result["explanation"])


if __name__ == "__main__":
    main()
