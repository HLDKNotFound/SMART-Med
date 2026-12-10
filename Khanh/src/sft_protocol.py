"""Shared, dependency-free answer protocol for mixed MedVQA SFT and evaluation."""

import re
import html

SYSTEM_PROMPT = (
    "You are a professional and experienced medical expert. "
    "Please analyze the given image to answer the question."
)


def answer_prompt(question: str, answer_type: str) -> str:
    return (
        f"Answer the following {answer_type} question using the medical image.\n"
        f"{question}\n"
        "Return only <answer>YOUR ANSWER</answer>. For free-form questions, "
        "give a concise, specific medical answer. Use YES/NO or one option letter "
        "when requested. Do not add an explanation inside the answer."
    )


def parse_assessment(text: str) -> tuple[str, str]:
    """Parse the two fields independently; absent certainty must not erase an answer."""
    answer = re.search(r"<answer>\s*(.*?)\s*</answer>", text or "", re.S | re.I)
    certainty = re.search(r"<certainty>\s*(.*?)\s*</certainty>", text or "", re.S | re.I)
    return (
        html.unescape(answer.group(1).strip()) if answer else "N/A",
        certainty.group(1).strip().upper() if certainty else "UNKNOWN",
    )
