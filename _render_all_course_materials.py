"""Render all public course lectures and notebooks into the static site."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

import nbformat


ROOT = Path.cwd()
SITE = ROOT / "site"
SOFFICE = Path(r"C:\Program Files\LibreOffice\program\soffice.com")


WEEK_INFO = {
    1: {
        "title": "Data preparation and EDA",
        "lede": "Turn biological tables into clear, reproducible and ML-ready data.",
        "pills": ["BladderBatch", "UCI mice protein", "Missingness and replicates"],
        "objectives": ["Identify the experimental unit and the meaning of rows and columns.", "Detect missing values, pseudo-missing values, replicates and confounders.", "Transpose and document a scikit-learn-compatible representation."],
        "note": "Start every practical with the universal data-preparation checklist before fitting a model.",
    },
    2: {
        "title": "Regression and evaluation",
        "lede": "Move from statistical relationships to predictions that can be evaluated, compared and explained.",
        "pills": ["Regression", "Loss and gradients", "Symbolic regression"],
        "objectives": ["Inspect distributions and assumptions before modeling.", "Compare linear, nonlinear and regularized regression models.", "Use validation, residuals and suitable metrics to judge generalization."],
        "note": "A lower training loss is not automatically a better biological model; compare performance on held-out data.",
    },
    3: {
        "title": "Regression, classification and model complexity",
        "lede": "Compare regression families, classification losses and flexible models while keeping evaluation honest.",
        "pills": ["Regression zoo", "Classification", "Model assumptions"],
        "objectives": ["Inspect distributions and data-preparation issues before fitting models.", "Visualize how polynomial, spline, LOESS and survival-style models behave.", "Compare classification losses, thresholds and confusion matrices."],
        "note": "Model complexity is useful only when it improves performance on data that was not used for fitting.",
    },
    4: {
        "title": "Dimensionality reduction, similarity and clustering",
        "lede": "Explore high-dimensional biological representations with PCA, manifold methods, nearest neighbors, SVMs and clustering.",
        "pills": ["PCA", "t-SNE and UMAP", "KNN, SVM and clustering"],
        "objectives": ["Relate PCA geometry to variance, orthogonality and compression.", "Compare nonlinear embeddings and inspect their hyperparameters.", "Use KNN, SVM, k-means, hierarchical clustering and DBSCAN."],
        "note": "Visual separation in an embedding is an exploratory result, not by itself evidence of a reliable classifier.",
    },
    5: {
        "title": "Tree-based ML and model optimization",
        "lede": "Build interpretable and high-performing ensembles for biological prediction and QSAR.",
        "pills": ["Decision trees", "RF and boosting", "Tuning and stacking"],
        "objectives": ["Explain impurity, information gain, tree depth and pruning.", "Compare bagging, random forests, gradient boosting, XGBoost, LightGBM and CatBoost.", "Tune models, inspect permutation importance and combine models with stacking."],
        "note": "Tree models can be powerful, but their estimates still depend on the split, representation and tuning procedure.",
    },
    6: {
        "title": "Neural networks and representation learning",
        "lede": "Understand how dense layers, activations, optimization and regularization build learned biological representations.",
        "pills": ["MLPs", "PyTorch and Keras", "Regularization"],
        "objectives": ["Trace a forward pass through affine layers and nonlinear activations.", "Relate batches, iterations, epochs, gradients and loss functions to training.", "Compare MLPs with classical models and inspect model structure and embeddings."],
        "note": "Keep the preprocessing, split and evaluation protocol fixed when comparing architectures.",
    },
    7: {
        "title": "Computer vision in biosciences",
        "lede": "Work with microscopy images, convolutional networks, detection, segmentation and model-assisted annotation.",
        "pills": ["CNNs", "YOLO and CVAT", "Cellpose and edge deployment"],
        "objectives": ["Inspect image shape, intensity, channels, formats and augmentation effects.", "Train and evaluate a small CNN for microscopy classification.", "Annotate and evaluate YOLO detections, inspect uncertainty and segment cells with Cellpose."],
        "note": "Image preprocessing and annotation conventions must match the assumptions made during model training.",
    },
    8: {
        "title": "Sequence models and biological foundation models",
        "lede": "Represent biological sequences with RNNs, LSTMs and pretrained protein language models.",
        "pills": ["RNN and LSTM", "ESM-2", "Embeddings and transfer learning"],
        "objectives": ["Understand recurrent state, sequence padding and prediction inspection.", "Generate and visualize pretrained sequence embeddings.", "Compare frozen, partially trainable and fine-tuned encoder strategies."],
        "note": "Large foundation models may require a GPU or remote server; start with a small local smoke test.",
    },
    9: {
        "title": "Graphs and graph neural networks",
        "lede": "Represent proteins and molecules as graphs and learn from node features, edges and graph-level structure.",
        "pills": ["PROTEINS", "GraphSAGE and GAT", "Transfer learning"],
        "objectives": ["Inspect nodes, edges, graph statistics and class labels.", "Compare baseline GNNs with GraphSAGE and attention-based GAT layers.", "Transfer an encoder between graph datasets and compare frozen and fine-tuned models."],
        "note": "Graph-level splits and graph statistics should be checked before interpreting a GNN result.",
    },
    10: {
        "title": "Cheminformatics and QSAR",
        "lede": "Turn molecular structures into descriptors, fingerprints and dynamic representations for property prediction.",
        "pills": ["RDKit", "Descriptors and fingerprints", "QSAR"],
        "objectives": ["Explain how molecular descriptors encode chemical and topological information.", "Compare descriptor, fingerprint and selected dynamic representations.", "Use scaffold-aware evaluation, feature selection and model comparison."],
        "note": "A chemically meaningful split is often more informative than a random split when estimating future compound performance.",
    },
    11: {
        "title": "Multimodal biological machine learning",
        "lede": "Combine complementary views of the same biological system with early, late and joint latent fusion.",
        "pills": ["Expression", "Microscopy embeddings", "Fusion and ablation"],
        "objectives": ["Explore each modality separately and check class balance and batch structure.", "Compare unimodal baselines with early and late fusion.", "Visualize joint latent spaces and test whether modalities provide complementary information."],
        "note": "The split must preserve the biological unit of independence, such as donor, slide, perturbation or compound.",
    },
    12: {
        "title": "Scientific ML, efficient inference and world models",
        "lede": "Connect model accuracy with deployment constraints, causal reasoning, physical structure and decision-making.",
        "pills": ["Compression", "Causal ML and PINNs", "World models and RL"],
        "objectives": ["Compare accuracy with latency, memory, throughput, reliability and energy.", "Understand quantization, pruning, distillation and edge inference.", "Distinguish observation from intervention and representation from simulation."],
        "note": "The preprocessing pipeline, model and deployment assumptions must be treated as one reproducible artifact.",
    },
    13: {
        "title": "The practical ML toolbox",
        "lede": "Discover, inspect and wrap useful pretrained models and interfaces for biological workflows.",
        "pills": ["Hugging Face", "Bioimage models", "Streamlit and Gradio"],
        "objectives": ["Find a model by task, input type, output type and license.", "Run small demonstrations from bioimage, molecular and general model repositories.", "Wrap an inference workflow in a simple user-facing application."],
        "note": "A useful model demo should make its inputs, outputs, assumptions and failure modes visible.",
    },
}


WEEK_IMAGES = {
    1: ("assets/weeks/week01.jpg", "Mouse used to introduce biological data"),
    2: ("assets/weeks/week02.png", "Palmer penguins"),
    3: ("https://simplyshells.com.au/wp-content/uploads/2025/08/Paua-shell-4-1500.jpg", "Paua shell representing nonlinear shape and complexity"),
    4: ("assets/weeks/week04.jpg", "Microscopy image for high-dimensional biological data"),
    6: ("assets/weeks/week06.jpg", "Microscopy maximum-intensity projection"),
    7: ("assets/weeks/week07.png", "Colony detection overlay"),
    8: ("assets/weeks/week08.jpg", "Protein sequence or foundation-model illustration"),
    9: ("assets/weeks/week09.jpg", "Graph neural network illustration"),
    10: ("assets/weeks/week10.jpg", "Molecular representation illustration"),
    11: ("assets/weeks/week11.jpg", "Multimodal biological representation"),
    12: ("assets/weeks/week12.jpg", "Petri dish image for deployment and edge AI"),
    13: ("assets/weeks/week13.jpg", "Microscopy orthogonal projection"),
}


def parse_quiz_questions(source: Path) -> list[dict]:
    """Read the full QA Markdown and return data for the interactive quiz."""
    text = source.read_text(encoding="utf-8")
    questions = []
    for block in re.split(r"\n---\s*\n", text):
        header = re.search(r"^### Question \d+: (.+)$", block, flags=re.MULTILINE)
        if not header:
            continue
        lines = [line.rstrip() for line in block.splitlines()]
        header_index = next(i for i, line in enumerate(lines) if line.startswith("### Question "))
        question_lines = []
        options = []
        for line in lines[header_index + 1:]:
            option = re.match(r"^- ([a-d])\) (.*)$", line)
            if option:
                options.append([option.group(1), option.group(2).strip()])
            elif line.startswith("**Correct Answer**:"):
                break
            elif line.strip() and not question_lines:
                question_lines.append(line.strip())

        correct_match = re.search(r"\*\*Correct Answer\*\*:\s*\*\*([^*]+)\*\*", block)
        explanation_match = re.search(
            r"\*\*Explanation\*\*:\s*(.*?)(?=\n\s*\Z)",
            block,
            flags=re.DOTALL,
        )
        if not correct_match or not options:
            continue
        explanation = explanation_match.group(1).strip() if explanation_match else "Review the explanation in the course quiz notes."
        explanation = re.sub(r"\s+", " ", explanation)
        questions.append(
            {
                "topic": next((line[3:].strip() for line in lines if line.startswith("## ")), "Course review"),
                "question": " ".join(question_lines),
                "options": options,
                "correct": correct_match.group(1).strip(),
                "explanation": explanation,
            }
        )
    if len(questions) != 27:
        raise ValueError(f"Expected 27 quiz questions, found {len(questions)}")
    return questions


def render_quiz() -> None:
    source = ROOT / "machine-learning-in-biosciences-quiz-qa.md"
    if not source.exists():
        raise FileNotFoundError(f"Quiz source not found: {source}")
    questions = parse_quiz_questions(source)
    output = """const quizQuestions = %s;\n\n""" % json.dumps(
        questions, ensure_ascii=False, indent=2
    )
    output += r'''const progressLabel = document.querySelector("#quiz-progress");
const scoreLabel = document.querySelector("#quiz-score");
const progressBar = document.querySelector("#quiz-progress-bar");
const topicLabel = document.querySelector("#quiz-topic");
const questionLabel = document.querySelector("#quiz-heading");
const optionsContainer = document.querySelector("#quiz-options");
const feedbackBox = document.querySelector("#quiz-feedback");
const submitButton = document.querySelector("#quiz-submit");
const nextButton = document.querySelector("#quiz-next");
const quizCard = document.querySelector(".quiz-card");
const summaryCard = document.querySelector("#quiz-summary");
const summaryTitle = document.querySelector("#quiz-summary-title");
const summaryText = document.querySelector("#quiz-summary-text");
const restartButton = document.querySelector("#quiz-restart");

let currentQuestion = 0;
let score = 0;
let answered = false;
let selectedOptions = new Set();

function correctKeys(item) {
  if (item.correct.toLowerCase() === "all") {
    return item.options.map(([key]) => key);
  }
  return item.correct.split(",").map((key) => key.trim().toLowerCase());
}

function isMultipleChoice(item) {
  return correctKeys(item).length > 1;
}

function renderQuestion() {
  const item = quizQuestions[currentQuestion];
  answered = false;
  selectedOptions = new Set();
  progressLabel.textContent = `Question ${currentQuestion + 1} of ${quizQuestions.length}`;
  scoreLabel.textContent = `Score: ${score}`;
  progressBar.style.width = `${(currentQuestion / quizQuestions.length) * 100}%`;
  topicLabel.textContent = item.topic;
  questionLabel.textContent = item.question;
  optionsContainer.replaceChildren();

  item.options.forEach(([key, text]) => {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "quiz-option";
    option.dataset.option = key;
    option.innerHTML = `<span class="quiz-option-key">${key}</span><span></span>`;
    option.querySelector("span:last-child").textContent = text;
    option.addEventListener("click", () => {
      if (isMultipleChoice(item)) {
        if (selectedOptions.has(key)) {
          selectedOptions.delete(key);
          option.classList.remove("is-selected");
        } else {
          selectedOptions.add(key);
          option.classList.add("is-selected");
        }
        submitButton.hidden = selectedOptions.size === 0;
      } else {
        selectAnswer([key]);
      }
    });
    optionsContainer.appendChild(option);
  });

  feedbackBox.hidden = true;
  feedbackBox.replaceChildren();
  feedbackBox.className = "quiz-feedback";
  submitButton.hidden = true;
  nextButton.hidden = true;
}

function selectAnswer(selected) {
  if (answered) return;
  answered = true;
  const item = quizQuestions[currentQuestion];
  const expected = correctKeys(item);
  const chosen = [...new Set(selected)].sort();
  const isCorrect = chosen.length === expected.length && expected.every((key) => chosen.includes(key));
  if (isCorrect) score += 1;

  document.querySelectorAll(".quiz-option").forEach((button) => {
    button.disabled = true;
    if (expected.includes(button.dataset.option)) button.classList.add("is-correct");
    if (chosen.includes(button.dataset.option) && !expected.includes(button.dataset.option)) {
      button.classList.add("is-incorrect");
    }
  });

  const heading = document.createElement("strong");
  heading.textContent = isCorrect ? "Correct" : "Not quite";
  feedbackBox.appendChild(heading);

  const comment = document.createElement("p");
  comment.textContent = item.explanation;
  feedbackBox.appendChild(comment);

  if (!isCorrect) {
    const answer = document.createElement("p");
    answer.innerHTML = `<strong>Correct answer:</strong> ${expected.join(", ")}`;
    feedbackBox.appendChild(answer);
  }

  feedbackBox.classList.add(isCorrect ? "is-success" : "is-error");
  feedbackBox.hidden = false;
  scoreLabel.textContent = `Score: ${score}`;
  submitButton.hidden = true;
  nextButton.textContent = currentQuestion === quizQuestions.length - 1 ? "See result" : "Next question";
  nextButton.hidden = false;
}

function showSummary() {
  quizCard.hidden = true;
  summaryCard.hidden = false;
  progressBar.style.width = "100%";
  summaryTitle.textContent = `${score} out of ${quizQuestions.length}`;
  summaryText.textContent = score === quizQuestions.length
    ? "Excellent work. You completed the full test."
    : "Review the explanations and try again.";
}

submitButton.addEventListener("click", () => selectAnswer([...selectedOptions]));
nextButton.addEventListener("click", () => {
  if (currentQuestion === quizQuestions.length - 1) {
    showSummary();
    return;
  }
  currentQuestion += 1;
  renderQuestion();
  questionLabel.focus();
});

restartButton.addEventListener("click", () => {
  currentQuestion = 0;
  score = 0;
  quizCard.hidden = false;
  summaryCard.hidden = true;
  renderQuestion();
});

renderQuestion();
'''
    (SITE / "assets" / "preparatory-quiz.js").write_text(output, encoding="utf-8")
    print(f"Rendered full quiz: {len(questions)} questions")


def url_path(path: Path) -> str:
    return quote(path.as_posix(), safe="/-_.()")


def clean_label(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip()


def render_deck(source: Path, week: int) -> dict:
    output_dir = SITE / "slides" / f"week{week}"
    download_dir = SITE / "downloads" / "lectures" / f"week{week}"
    output_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, download_dir / source.name)

    pdf_path = output_dir / (source.name if source.suffix.lower() == ".pdf" else f"{source.stem}.pdf")
    if not pdf_path.exists() and source.suffix.lower() == ".pdf":
        shutil.copy2(source, pdf_path)
    elif not pdf_path.exists():
        profile = Path(tempfile.mkdtemp(prefix="kse-libreoffice-"))
        try:
            command = [
                str(SOFFICE),
                f"-env:UserInstallation=file:///{profile.as_posix()}",
                "--headless",
                "--convert-to",
                "pdf:impress_pdf_Export",
                "--outdir",
                str(output_dir),
                str(source),
            ]
            subprocess.run(command, check=True, timeout=240, capture_output=True, text=True)
        finally:
            shutil.rmtree(profile, ignore_errors=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"LibreOffice did not create {pdf_path}")

    return {
        "title": clean_label(source.stem),
        "pdf": url_path(pdf_path.relative_to(SITE)),
        "download": url_path((download_dir / source.name).relative_to(SITE)),
    }


def render_notebook(source: Path, week_label: str) -> dict:
    output_dir = SITE / "notebooks" / week_label
    download_dir = SITE / "downloads" / "notebooks" / week_label
    output_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, download_dir / source.name)

    output_stem = source.stem
    command = [
        "py",
        "-3",
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "html",
        "--output-dir",
        str(output_dir),
        "--output",
        output_stem,
        str(source),
    ]
    html_path = output_dir / f"{output_stem}.html"
    if not html_path.exists():
        subprocess.run(command, check=True, timeout=300)
    if not html_path.exists():
        raise FileNotFoundError(f"nbconvert did not create {html_path}")

    return {
        "title": clean_label(source.stem),
        "html": url_path(html_path.relative_to(SITE)),
        "download": url_path((download_dir / source.name).relative_to(SITE)),
    }


def render_competition_notebook(source: Path) -> dict:
    """Render the student-facing competition notebook outside the week folders."""
    return render_notebook(source, "competition")


def page_shell(title: str, current: str, body: str) -> str:
    nav = (
        '<a href="index.html">Course</a>'
        '<a href="weeks.html"' + (' aria-current="page"' if current == "weeks" else '') + '>Weeks</a>'
        '<a href="multimodal.html"' + (' aria-current="page"' if current == "competition" else '') + '>Competition</a>'
        '<a href="test.html"' + (' aria-current="page"' if current == "test" else '') + '>Test</a>'
        '<a href="resources.html"' + (' aria-current="page"' if current == "resources" else '') + '>Resources</a>'
        '<a href="http://13.61.19.240/" target="_blank" rel="noopener">Live leaderboard</a>'
    )
    return f'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><link rel="stylesheet" href="styles.css"></head>
<body>
  <header class="site-header">
    <a class="brand" href="index.html"><span class="brand-mark"><img src="assets/cat-logo.png" alt=""></span>KSE · ML Bioinformatics</a>
    <nav class="site-nav" aria-label="Main navigation">{nav}</nav>
  </header>
  <main class="page-shell">{body}</main>
  <footer class="footer"><div class="page-shell footer-inner"><a href="index.html">← Back to course</a><span>KSE · Machine Learning for Bioinformatics</span></div></footer>
</body></html>
'''


def resource_card(item: dict, kind: str) -> str:
    if kind == "lecture":
        return (
            f'<article class="card resource-card"><div class="resource-icon">L</div>'
            f'<h3>{item["title"]}</h3><p>Rendered lecture deck and editable source.</p>'
            f'<a class="card-link" href="{item["pdf"]}">Open rendered slides →</a>'
            f'<a class="card-link" href="{item["download"]}" download>Download PowerPoint</a></article>'
        )
    return (
        f'<article class="card resource-card"><div class="resource-icon">N</div>'
        f'<h3>{item["title"]}</h3><p>Browser preview and downloadable notebook.</p>'
        f'<a class="card-link" href="{item["html"]}">Open rendered notebook →</a>'
        f'<a class="card-link" href="{item["download"]}" download>Download .ipynb</a></article>'
    )


def week_image_html(week: int, class_name: str = "week-card-image") -> str:
    image = WEEK_IMAGES.get(week)
    if not image:
        return ""
    src, alt = image
    return f'<img class="{class_name}" src="{escape(src, quote=True)}" alt="{escape(alt, quote=True)}" loading="lazy">'


def week_navigation(week: int) -> str:
    previous = (
        f'<a class="week-nav-link" href="week{week - 1}.html">&larr; Week {week - 1:02d}</a>'
        if week > 1
        else '<span class="week-nav-placeholder"></span>'
    )
    following = (
        f'<a class="week-nav-link" href="week{week + 1}.html">Week {week + 1:02d} &rarr;</a>'
        if week < 13
        else '<span class="week-nav-placeholder"></span>'
    )
    return (
        '<section class="week-navigation" aria-label="Week navigation">'
        f'{previous}<a class="week-nav-home" href="weeks.html">All weeks</a>{following}'
        '</section>'
    )


def ensure_week_navigation(path: Path, week: int) -> None:
    text = path.read_text(encoding="utf-8")
    if 'class="week-navigation"' not in text:
        text = text.replace("</main>", week_navigation(week) + "\n  </main>")
        path.write_text(text, encoding="utf-8")


def generate_week_page(week: int, lecture: dict | None, notebooks: list[dict]) -> None:
    info = WEEK_INFO[week]
    lecture_html = resource_card(lecture, "lecture") if lecture else (
        '<article class="card resource-card"><div class="resource-icon">L</div>'
        '<h3>Lecture coming soon</h3><p>The lecture deck will be added when released.</p></article>'
    )
    notebook_html = "".join(resource_card(item, "notebook") for item in notebooks)
    pills = "".join(f'<span class="meta-pill">{pill}</span>' for pill in info["pills"])
    objectives = "".join(f'<li>{objective}</li>' for objective in info["objectives"])
    image_html = week_image_html(week, "week-feature-image")
    body = f'''
    <section class="page-intro"><p class="eyebrow">Week {week:02d} &middot; course materials</p>
      <h1>{info["title"]}</h1><p class="lede">{info["lede"]}</p><div class="meta-row">{pills}</div>{image_html}</section>
    <section class="section"><div class="section-heading"><div><p class="kicker">Materials</p><h2>Learn, practice and compare</h2></div><p>Use the rendered preview or download the editable files.</p></div>
      <div class="card-grid">{lecture_html}</div></section>
    <section class="section"><div class="section-heading"><div><p class="kicker">Practicals</p><h2>Work through the notebooks</h2></div></div>
      <div class="card-grid">{notebook_html or '<div class="card"><h3>Practical coming soon</h3><p>No notebook has been released for this week yet.</p></div>'}</div></section>
    <section class="section split"><div class="card"><p class="kicker">Learning objectives</p><h2>What to focus on</h2><ul class="check-list">{objectives}</ul></div><div class="note"><strong>Working principle</strong><br><br>{info["note"]}</div></section>
    {week_navigation(week)}
    '''
    (SITE / f"week{week}.html").write_text(page_shell(f"Week {week:02d} · {info['title']}", "weeks", body), encoding="utf-8")


def main() -> None:
    if not SOFFICE.exists():
        raise FileNotFoundError(f"LibreOffice was not found at {SOFFICE}")

    render_quiz()

    lectures = {}
    for source in sorted((ROOT / "lectures").glob("week*/**/*")):
        if source.suffix.lower() not in {".pptx", ".pdf"}:
            continue
        week = int(source.parent.name.replace("week", ""))
        lectures[week] = render_deck(source, week)
        print("Rendered lecture:", source)

    notebooks = {}
    for source in sorted((ROOT / "practicals").glob("week*/*.ipynb")):
        week_label = source.parent.name
        week = int(week_label.replace("week", ""))
        notebooks.setdefault(week, []).append(render_notebook(source, week_label))
        print("Rendered notebook:", source)

    competition_source = ROOT / "practicals" / "student_release" / "Multimodal_MOA_Submission_Template.ipynb"
    competition_notebook = None
    if competition_source.exists():
        competition_notebook = render_competition_notebook(competition_source)
        print("Rendered competition notebook:", competition_source)

    for week in range(1, 14):
        # Weeks 1 and 2 have carefully authored landing pages. Keep them intact;
        # generated pages are used for the later weeks.
        if week >= 3:
            generate_week_page(week, lectures.get(week), notebooks.get(week, []))

    # The authored Week 1/2 pages historically link to these flat preview paths.
    # Keep those links valid while also retaining the grouped rendered notebooks.
    for week in (1, 2):
        practical = next(
            (item for item in notebooks.get(week, []) if "REPORT" not in item["title"].upper()),
            None,
        )
        if practical:
            source_html = SITE / practical["html"]
            shutil.copy2(source_html, SITE / "notebooks" / f"week{week}.html")

    for week in range(1, 14):
        ensure_week_navigation(SITE / f"week{week}.html", week)

    if competition_notebook:
        competition_page = SITE / "multimodal.html"
        text = competition_page.read_text(encoding="utf-8")
        link = (
            f'<a class="button secondary" href="{competition_notebook["html"]}">'
            "Open submission notebook</a>"
        )
        marker = '<a class="button" href="#brief">Read the challenge brief</a>'
        if "Open submission notebook" not in text:
            text = text.replace(marker, marker + " " + link)
            competition_page.write_text(text, encoding="utf-8")

    cards = []
    for week in range(1, 14):
        status = "Released" if week in lectures or week in notebooks else "Coming soon"
        status_class = "" if status == "Released" else " planned"
        info = WEEK_INFO[week]
        cards.append(
            f'<article class="card">{week_image_html(week)}<span class="status{status_class}">{status}</span>'
            f'<span class="week-number">Week {week:02d}</span><h3>{info["title"]}</h3>'
            f'<p>{info["lede"]}</p>'
            f'<a class="card-link" href="week{week}.html">Open Week {week:02d} &rarr;</a></article>'
        )
    body = (
        '''
    <section class="page-intro"><p class="eyebrow">Course map</p><h1>All weeks</h1>
      <p class="lede">Browse every released lecture deck and practical notebook.</p></section>
    <section class="section"><div class="card-grid">'''
        + "".join(cards)
        + "</div></section>"
    )
    (SITE / "weeks.html").write_text(page_shell("All weeks · KSE ML Bioinformatics", "weeks", body), encoding="utf-8")
    print("Generated week pages and weeks index")


if __name__ == "__main__":
    main()
