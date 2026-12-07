const quizQuestions = [
  {
    topic: "Neural networks",
    question: "When using PyTorch's nn.CrossEntropyLoss for multi-class classification, what should the final linear layer normally return?",
    options: [
      ["a", "Raw, unnormalized logits for each class."],
      ["b", "Probabilities after an explicit nn.Softmax() layer."],
      ["c", "A single scalar containing the predicted class index."],
      ["d", "Binary labels encoded as strings."]
    ],
    correct: "a",
    explanation: "nn.CrossEntropyLoss applies the required log-softmax operation internally in a numerically stable way. The model should therefore return raw logits.",
    feedback: {
      b: "Softmax is already included inside CrossEntropyLoss; applying it first is unnecessary and can reduce numerical stability.",
      c: "The final layer must provide one score per class, not a single already-decided class index.",
      d: "Class labels should be represented as integer targets or another supported encoded format, not strings returned by the model."
    }
  },
  {
    topic: "Computer vision",
    question: "What does Intersection over Union (IoU) measure when evaluating an object-detection prediction?",
    options: [
      ["a", "The ratio of correctly classified pixels to all image pixels."],
      ["b", "The overlap between a predicted bounding box and a ground-truth bounding box."],
      ["c", "The number of convolutional filters used by the detector."],
      ["d", "The correlation between image brightness and object count."]
    ],
    correct: "b",
    explanation: "IoU is the area of intersection divided by the area of union of two boxes. It measures how closely a predicted localization matches the annotated object.",
    feedback: {
      a: "Pixel accuracy evaluates segmentation or pixel classification, not bounding-box overlap.",
      c: "The number of filters describes model architecture and does not measure localization quality.",
      d: "Thats bad. Brightness and object count may be biologically related, but they are not the definition of IoU."
    }
  },
  {
    topic: "Sequence models",
    question: "Why can an LSTM preserve useful information over longer sequences than a basic recurrent neural network?",
    options: [
      ["a", "It replaces all sequential computation with a fixed PCA projection."],
      ["b", "It uses gated updates that regulate what information is forgotten, stored, and exposed."],
      ["c", "It guarantees that every token receives the same hidden-state vector."],
      ["d", "It removes the need for a loss function during training."]
    ],
    correct: "b",
    explanation: "LSTM forget, input, and output gates control information flow through the cell state and hidden state. This helps preserve useful information during long sequences.",
    feedback: {
      a: "PCA is a dimensionality-reduction method and does not provide the recurrent memory mechanism of an LSTM.",
      c: "LSTM hidden states are input- and history-dependent; the same vector is not assigned to every token.",
      d: "LSTMs still require a task-specific loss function and gradient-based training."
    }
  },
  {
    topic: "Graph neural networks",
    question: "What is the central operation performed during a message-passing layer of a graph neural network?",
    options: [
      ["a", "It sorts all nodes alphabetically before fitting a linear model."],
      ["b", "It aggregates information from neighboring nodes and combines it with the node's current representation."],
      ["c", "It converts every graph into an unrelated image before training."],
      ["d", "It removes all edges so that every node is treated independently."]
    ],
    correct: "b",
    explanation: "A message-passing layer updates each node using features from its local neighborhood, followed by a learnable transformation and usually a nonlinear activation.",
    feedback: {
      a: "Node ordering is not the basis of graph learning; the connectivity structure determines the neighborhood.",
      c: "A graph neural network operates directly on graph nodes, edges and features; conversion to an unrelated image is not required.",
      d: "Removing all edges would eliminate the neighborhood information that message passing is designed to use."
    }
  },
  {
    topic: "Cheminformatics and QSAR",
    question: "Why is a scaffold split useful when evaluating a model intended to generalize to chemically novel compounds?",
    options: [
      ["a", "It places structurally related molecular scaffolds in both training and test sets to maximize random similarity."],
      ["b", "It separates compounds according to core chemical structures, making the test set more representative of novel scaffolds."],
      ["c", "It removes all molecules containing rings before model training."],
      ["d", "It guarantees that every molecular descriptor has a Gaussian distribution."]
    ],
    correct: "b",
    explanation: "Scaffold splitting reduces structural overlap between training and test sets and better tests extrapolation to new chemical series.",
    feedback: {
      a: "Mixing related scaffolds across splits increases structural similarity and can make evaluation overly optimistic.",
      c: "Scaffold splitting does not remove ring-containing molecules; it groups compounds according to their core structures.",
      d: "The split strategy does not guarantee any particular statistical distribution for molecular descriptors."
    }
  },
  {
    topic: "Multimodal fusion",
    question: "Which statement correctly distinguishes early fusion from late fusion?",
    options: [
      ["a", "Early fusion combines feature representations before prediction, whereas late fusion combines outputs from separate modality-specific models."],
      ["b", "Early fusion can only use images, whereas late fusion can only use gene-expression data."],
      ["c", "Late fusion requires all modalities to have identical numbers of input features."],
      ["d", "Early fusion does not require labels, whereas late fusion always uses unsupervised learning."]
    ],
    correct: "a",
    explanation: "Early fusion combines modality features before prediction. Late fusion trains separate modality-specific predictors and combines their probabilities or decisions at the end.",
    feedback: {
      b: "Both early and late fusion can combine images, expression, molecular, clinical and other modalities.",
      c: "Late-fusion models can use different feature dimensions because each modality has its own model.",
      d: "Both approaches are commonly used in supervised learning when labels are available. Xgboost????."
    }
  }
];

const progressLabel = document.querySelector("#quiz-progress");
const scoreLabel = document.querySelector("#quiz-score");
const progressBar = document.querySelector("#quiz-progress-bar");
const topicLabel = document.querySelector("#quiz-topic");
const questionLabel = document.querySelector("#quiz-heading");
const optionsContainer = document.querySelector("#quiz-options");
const feedbackBox = document.querySelector("#quiz-feedback");
const nextButton = document.querySelector("#quiz-next");
const quizCard = document.querySelector(".quiz-card");
const summaryCard = document.querySelector("#quiz-summary");
const summaryTitle = document.querySelector("#quiz-summary-title");
const summaryText = document.querySelector("#quiz-summary-text");
const restartButton = document.querySelector("#quiz-restart");

let currentQuestion = 0;
let score = 0;
let answered = false;

function renderQuestion() {
  const item = quizQuestions[currentQuestion];
  answered = false;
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
    option.innerHTML = `<span class="quiz-option-key">${key}</span><span>${text}</span>`;
    option.addEventListener("click", () => selectAnswer(key));
    optionsContainer.appendChild(option);
  });

  feedbackBox.hidden = true;
  feedbackBox.replaceChildren();
  feedbackBox.className = "quiz-feedback";
  nextButton.hidden = true;
}

function selectAnswer(selected) {
  if (answered) return;
  answered = true;
  const item = quizQuestions[currentQuestion];
  const isCorrect = selected === item.correct;
  if (isCorrect) score += 1;

  document.querySelectorAll(".quiz-option").forEach((button) => {
    button.disabled = true;
    if (button.dataset.option === item.correct) button.classList.add("is-correct");
    if (button.dataset.option === selected && !isCorrect) button.classList.add("is-incorrect");
  });

  const heading = document.createElement("strong");
  heading.textContent = isCorrect ? "Correct" : "Not quite";
  feedbackBox.appendChild(heading);

  const comment = document.createElement("p");
  comment.textContent = isCorrect ? item.explanation : item.feedback[selected];
  feedbackBox.appendChild(comment);

  if (!isCorrect) {
    const answer = document.createElement("p");
    answer.innerHTML = `<strong>Correct answer:</strong> ${item.correct}`;
    feedbackBox.appendChild(answer);
  }

  feedbackBox.classList.add(isCorrect ? "is-success" : "is-error");
  feedbackBox.hidden = false;
  scoreLabel.textContent = `Score: ${score}`;
  nextButton.textContent = currentQuestion === quizQuestions.length - 1 ? "See result" : "Next question";
  nextButton.hidden = false;
}

function showSummary() {
  quizCard.hidden = true;
  summaryCard.hidden = false;
  progressBar.style.width = "100%";
  summaryTitle.textContent = `${score} out of ${quizQuestions.length}`;
  summaryText.textContent = score === quizQuestions.length
    ? "Excellent work. You are ready to move from revision to the practical notebooks."
    : "Review the feedback above, then try the quiz again or revisit the relevant lecture and practical.";
}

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
