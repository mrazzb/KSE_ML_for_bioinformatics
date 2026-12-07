"""Create print-ready instructor and student versions of the quiz."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "machine-learning-in-biosciences-quiz-qa.md"
STUDENT = ROOT / "machine-learning-in-biosciences-quiz.md"
INSTRUCTOR_PRINT = ROOT / "machine-learning-in-biosciences-quiz-qa-print.md"

FRONT_MATTER = """---
title: "Machine Learning in Biosciences: Deep Learning"
subtitle: "Weeks 6–12 quiz"
author: "KSE"
format:
  typst:
    papersize: a4
    margin:
      x: 18mm
      y: 16mm
    fontsize: 10pt
    toc: false
---

"""


def student_body(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    skipping = False

    for line in lines:
        if line.startswith("**Correct Answer**:"):
            skipping = True
            continue
        if line.startswith("**Explanation**:"):
            skipping = True
            continue
        if skipping:
            if line.strip() == "---":
                output.append(line)
                skipping = False
            elif line.startswith("## ") or line.startswith("### Question "):
                skipping = False
                output.append(line)
            continue
        output.append(line)

    return "\n".join(output).strip() + "\n"


def format_answer_options(text: str) -> str:
    """Give every multiple-choice option its own visibly separated line."""
    lines = text.splitlines()
    output: list[str] = []
    option_pattern = re.compile(r"^-\s+[a-d]\)\s+")
    previous_was_option = False

    for line in lines:
        is_option = bool(option_pattern.match(line))
        if is_option and previous_was_option:
            output.append("")
        output.append(line)
        previous_was_option = is_option

    return "\n".join(output)


def main() -> None:
    source_text = SOURCE.read_text(encoding="utf-8")
    formatted_source = format_answer_options(source_text)
    STUDENT.write_text(FRONT_MATTER + student_body(formatted_source), encoding="utf-8")
    INSTRUCTOR_PRINT.write_text(FRONT_MATTER + formatted_source.strip() + "\n", encoding="utf-8")

    questions = source_text.count("### Question ")
    student_questions = STUDENT.read_text(encoding="utf-8").count("### Question ")
    if questions != student_questions:
        raise RuntimeError(f"Question count changed: source={questions}, student={student_questions}")
    print(f"Created {questions} questions in the student version.")
    print("Student Markdown:", STUDENT.name)
    print("Instructor print source:", INSTRUCTOR_PRINT.name)


if __name__ == "__main__":
    main()
