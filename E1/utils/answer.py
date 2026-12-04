"""Extract the final answer from a generated solution (same rule as the authors' evaluator and reward)."""
import re


def extract_answer(text: str) -> str:
    """Text between <answer> and </answer>; with only an opening tag, the text after it up to '<' or a newline."""
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    pos = text.lower().rfind("<answer>")
    if pos != -1:
        m2 = re.search(r"(.*?)(<|\n|$)", text[pos + len("<answer>"):], flags=re.DOTALL)
        if m2:
            return m2.group(1).strip()
    return ""
