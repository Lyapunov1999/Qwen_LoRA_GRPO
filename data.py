"""Competition data, chat prompts, and exact answer parsing."""

import re
from pathlib import Path
from string import Formatter


DATA_DIR = Path(__file__).resolve().parent / "data"
DIFFICULTIES = ("easy", "medium", "hard")
SPLIT_SIZES = {"train": 1800, "validation": 300, "test": 600}
INVALID_ANSWER = -999999  # Placeholder in the supplied submission template.
DEFAULT_PROMPT_TEMPLATE = (
    "Calculate {expression}.\n"
    "End your response with a separate line in the format FINAL: <integer>."
)
SIGNED_INTEGER = re.compile(r"[+-]?[0-9]+")
FINAL_LINE = re.compile(rf"FINAL: ({SIGNED_INTEGER.pattern})")


def validate_prompt_template(template: str) -> None:
    fields = [
        (field, spec, conversion)
        for _, field, spec, conversion in Formatter().parse(template)
        if field is not None
    ]
    if not fields or any(field != ("expression", "", None) for field in fields):
        raise ValueError("The prompt template must use {expression} and no other fields.")


def make_prompt(expression: str, template: str = DEFAULT_PROMPT_TEMPLATE) -> list[dict[str, str]]:
    validate_prompt_template(template)
    return [{"role": "user", "content": template.format(expression=expression)}]


def parse_final_answer(completion: str) -> int | None:
    lines = completion.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or any(line.lstrip().startswith("FINAL:") for line in lines[:-1]):
        return None
    match = FINAL_LINE.fullmatch(lines[-1])
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def load_split(data_dir: str | Path, split: str):
    """Read a complete competition split with string IDs and integer answers."""
    import pandas as pd

    if split not in SPLIT_SIZES:
        raise ValueError(f"Unknown split: {split!r}")
    path = Path(data_dir) / f"{split}.csv"
    columns = {"id", "expression", "difficulty"}
    if split != "test":
        columns.add("answer")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(frame.columns) != columns:
        raise ValueError(f"{path} must have exactly these columns: {sorted(columns)}")
    if len(frame) != SPLIT_SIZES[split]:
        raise ValueError(f"{path} must contain {SPLIT_SIZES[split]} rows, got {len(frame)}")
    if not frame["id"].str.strip().ne("").all() or not frame["id"].is_unique:
        raise ValueError(f"{path} contains empty or duplicate question IDs")
    if not frame["expression"].str.strip().ne("").all():
        raise ValueError(f"{path} contains empty expressions")
    per_difficulty = SPLIT_SIZES[split] // len(DIFFICULTIES)
    if frame["difficulty"].value_counts().to_dict() != dict.fromkeys(DIFFICULTIES, per_difficulty):
        raise ValueError(f"{path} must contain {per_difficulty} rows at each difficulty")
    if "answer" in columns:
        if not frame["answer"].str.fullmatch(SIGNED_INTEGER).all():
            raise ValueError(f"{path} contains non-integer reference answers")
        frame["answer"] = frame["answer"].map(int)
    return frame


def load_submission_template(data_dir: str | Path, test):
    """Validate the template and preserve its ID order for submission."""
    import pandas as pd

    path = Path(data_dir) / "sample_submission.csv"
    template = pd.read_csv(path, dtype=str, keep_default_na=False)
    if template.columns.tolist() != ["id", "answer"]:
        raise ValueError(f"{path} must have exactly the columns id,answer in that order")
    if len(template) != SPLIT_SIZES["test"] or not template["id"].is_unique:
        raise ValueError(f"{path} must contain {SPLIT_SIZES['test']} unique question IDs")
    if set(template["id"]) != set(test["id"]):
        raise ValueError("The submission template does not match the test question IDs")
    if not template["answer"].eq(str(INVALID_ANSWER)).all():
        raise ValueError(f"{path} no longer uses the expected placeholder {INVALID_ANSWER}")
    return template


def split_development(rows):
    """Hold out the same 40 supplied training examples per difficulty for screening."""
    development = rows.groupby("difficulty", sort=False).sample(n=40, random_state=103)
    return rows.drop(development.index), development.sort_index()


def training_dataset(
    data_dir: str | Path,
    stage: str,
    template: str = DEFAULT_PROMPT_TEMPLATE,
    limit: int | None = None,
    curriculum: str | None = None,
    development: bool = False,
):
    """Build native TRL examples from the training CSV only."""
    from datasets import Dataset

    if stage not in {"sft", "grpo"}:
        raise ValueError(f"Unknown training stage: {stage!r}")
    rows = load_split(data_dir, "train")
    if development:
        rows, _ = split_development(rows)
    if limit is not None:
        if not 1 <= limit <= len(rows):
            raise ValueError(f"Training limit must be between 1 and {len(rows)}")
        rows = rows.iloc[:limit]
    if curriculum in {"medium_focus", "hard_focus", "medium_hard_focus"}:
        import pandas as pd

        # Oversample selected difficulties without discarding any supplied rows.
        selected = curriculum.removesuffix("_focus").split("_")
        rows = pd.concat([rows, rows[rows["difficulty"].isin(selected)]], ignore_index=True)
    elif curriculum is not None:
        orders = {"easy_to_hard": DIFFICULTIES, "hard_to_easy": DIFFICULTIES[::-1]}
        if stage != "grpo" or curriculum not in orders:
            raise ValueError(f"Unsupported {stage} curriculum: {curriculum!r}")
        ranks = {name: rank for rank, name in enumerate(orders[curriculum])}
        rows = rows.sort_values("difficulty", key=lambda series: series.map(ranks), kind="stable")

    examples = []
    for row in rows.itertuples(index=False):
        prompt = make_prompt(row.expression, template)
        if stage == "sft":
            completion = [{"role": "assistant", "content": f"FINAL: {row.answer}"}]
            examples.append({"prompt": prompt, "completion": completion})
        else:
            examples.append({"prompt": prompt, "answer": row.answer})
    return Dataset.from_list(examples)
