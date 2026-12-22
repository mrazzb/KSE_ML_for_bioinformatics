const quizQuestions = [
  {"topic":"Data splitting and leakage","question":"You've got 600 measurements from 60 patients (10 each). A random row split gives amazing test scores, but once you hold out whole patients, performance tanks. What's going on?","options":[["a","Class imbalance is messing with the model"],["b","The patient-wise split bumped up the feature dimensionality"],["c","Rows from the same patient landed in both train and test, so information leaked"],["d","The learning rate was too small"]],"correct":"c","explanation":"Rows from the same patient are not independent. A random row split lets patient-specific patterns appear in both training and test data, producing leakage and overly optimistic scores."},
  {"topic":"Regression assumptions","question":"Your linear regression residuals are centered at zero, but they fan out as fitted values grow. What's the most sensible fix?","options":[["a","Drop the intercept"],["b","Swap the response for a binary label"],["c","Add more PCA components"],["d","Transform the response (e.g. log) or use weighted least squares"]],"correct":"d","explanation":"A fan-shaped residual pattern indicates non-constant variance (heteroscedasticity). A response transformation or weighted least squares can make the variance more stable."},
  {"topic":"Regression metrics","question":"Same test set, two models. A: MAE = 2.0, RMSE = 6.0. B: MAE = 2.4, RMSE = 3.1. What's the most reasonable takeaway?","options":[["a","Model A probably has a few really big errors"],["b","Model B has the lower average absolute error"],["c","Model A beats Model B on every single sample"],["d","The two must have the same residual variance"]],"correct":"a","explanation":"Model A has a lower MAE overall but a much larger RMSE. Because RMSE emphasizes large errors, A probably has a few unusually large residuals."},
  {"topic":"Model complexity","question":"You fit polynomials of degree 1 to 12. Training error keeps dropping, but validation error bottoms out at degree 5 and then climbs. How do you read that?","options":[["a","Past degree 5 the model underfits more and more"],["b","Degree 5 is the best trade-off we've seen so far"],["c","Go with degree 12, since it has the lowest training error"],["d","Rising validation error means the validation set is broken"]],"correct":"b","explanation":"Training error alone rewards complexity. The minimum validation error at degree 5 indicates the best observed balance between underfitting and overfitting."},
  {"topic":"Classification thresholds","question":"Your binary classifier gives calibrated probabilities. You lower the threshold from 0.5 to 0.2. What usually happens?","options":[["a","Recall drops, precision rises"],["b","Both recall and precision are guaranteed to rise"],["c","Nothing changes unless you retrain"],["d","Recall goes up, precision may go down"]],"correct":"d","explanation":"A lower threshold labels more samples as positive. This usually captures more true positives (higher recall), but also more false positives, which can reduce precision."},
  {"topic":"Imbalanced classification","question":"(Select all that apply) Your data is heavily imbalanced, and the rare class is the one you actually care about. Which of these are reasonable?","options":[["a","Report only overall accuracy"],["b","Check recall for the minority class"],["c","Use macro-F1"],["d","Look at the confusion matrix"]],"correct":"b, c, d","explanation":"Accuracy can hide poor minority-class performance. Minority recall, macro-F1, and the confusion matrix provide more informative views of performance across classes."},
  {"topic":"Preprocessing leakage","question":"You standardize the entire dataset first and then run 5-fold CV. Why is that a problem?","options":[["a","The validation folds influenced the mean and SD used for scaling"],["b","Standardizing changes the number of observations"],["c","CV doesn't work on standardized data"],["d","Standardizing stops models from learning nonlinear patterns"]],"correct":"a","explanation":"The validation folds have influenced the scaling parameters. Fit preprocessing inside each training fold, usually with a Pipeline, to avoid leakage."},
  {"topic":"PCA","question":"Your predictors are in millimeters, kilograms, and percentages, and you run PCA without scaling. What's the main risk?","options":[["a","PCA turns the variables into categories"],["b","The components stop being orthogonal"],["c","Variables with big numeric variance dominate the components"],["d","You lose samples"]],"correct":"c","explanation":"PCA is variance-driven. Variables with larger units or numeric variance can dominate the principal components unless features are appropriately scaled."},
  {"topic":"Regularized regression","question":"You have 200 correlated predictors, you suspect only about 15 really matter, and you want the model itself to drop the useless ones. What's the best fit?","options":[["a","Ridge regression, because it sets unimportant coefficients exactly to zero"],["b","Ordinary least squares, because it is unbiased"],["c","Lasso, because the L1 penalty can shrink coefficients exactly to zero"],["d","Ridge with the penalty set to zero"]],"correct":"c","explanation":"Lasso uses an L1 penalty, which can set coefficients exactly to zero and therefore perform embedded feature selection. Ridge generally shrinks coefficients without removing them."},
  {"topic":"t-SNE","question":"Your t-SNE plot shows two nicely separated blobs. What can you safely conclude?","options":[["a","The classes are definitely distinct in the original space"],["b","There's some local structure worth investigating further"],["c","The distance between blob centers is quantitatively meaningful"],["d","A classifier will hit 100% accuracy"]],"correct":"b","explanation":"t-SNE is useful for exploring local neighborhoods, but it can distort global distances and create apparent separation. Confirm the pattern with quantitative evaluation."},
  {"topic":"KNN","question":"KNN works great at k = 3 but badly at k = 75. Most plausible reason?","options":[["a","Large k makes it hypersensitive to individual neighbors"],["b","Large k causes overflow in the Euclidean distance"],["c","Large k gives a much smoother boundary with higher bias"],["d","Large k turns KNN into linear regression"]],"correct":"c","explanation":"Increasing k averages over a larger neighborhood. This smooths the decision boundary, reducing variance but increasing bias and potentially underfitting local structure."},
  {"topic":"RBF SVM","question":"Your RBF SVM nails the training data but flops on validation. What most directly makes it less flexible?","options":[["a","Decrease gamma"],["b","Increase gamma a lot"],["c","Manually add more support vectors"],["d","Skip feature scaling"]],"correct":"a","explanation":"A smaller gamma gives each training point a broader influence and produces a smoother, less flexible RBF decision function. Increasing gamma usually makes the boundary more local and complex."},
  {"topic":"SVM and logistic regression","question":"A linear SVM and logistic regression get about the same test accuracy. How do their objectives differ?","options":[["a","SVM minimizes squared error, logistic regression maximizes a margin"],["b","SVM maximizes a margin, logistic regression minimizes probabilistic log-loss"],["c","Logistic regression is nonlinear, a linear SVM isn't"],["d","SVM needs categorical predictors, logistic regression doesn't"]],"correct":"b","explanation":"A linear SVM optimizes a margin-based hinge-loss objective, while logistic regression models class probabilities by minimizing log-loss."},
  {"topic":"K-means","question":"K-means gives wildly different clusters with different random seeds. Why?","options":[["a","It shuffles the labels between runs"],["b","Its distance metric randomizes after fitting"],["c","The number of features changes automatically"],["d","The objective can land in different local optima depending on initialization"]],"correct":"d","explanation":"K-means is an iterative optimization procedure. Different initial centroids can lead it to different local optima, so repeated fits may produce different clusterings."},
  {"topic":"K-means assumptions","question":"(Select all that apply) When is plain K-means a bad pick?","options":[["a","Clusters are compact and similar in size"],["b","Clusters are curved or non-convex"],["c","There are big outliers"],["d","Features are on very different scales"]],"correct":"b, c, d","explanation":"K-means assumes roughly compact, spherical clusters and is sensitive to scale and outliers. Curved clusters, strong outliers, or unscaled features can produce misleading assignments."},
  {"topic":"Density-based clustering","question":"Your data has two crescent-shaped clusters plus some scattered noise points. Which method is the most natural fit?","options":[["a","K-means with k = 2 on standardized data"],["b","Hierarchical clustering with Ward linkage"],["c","A Gaussian mixture with two spherical components"],["d","DBSCAN, since it finds dense regions of any shape and flags noise"]],"correct":"d","explanation":"DBSCAN groups connected dense regions without requiring spherical clusters and can label isolated low-density points as noise."},
  {"topic":"Random forests","question":"A Random Forest clearly beats a single deep tree on test data, with similar training accuracy. Why?","options":[["a","Every tree in the forest has lower bias than a deep tree"],["b","Averaging decorrelated trees reduces variance"],["c","The forest removes irrelevant features before fitting"],["d","The forest turns classification into dimensionality reduction"]],"correct":"b","explanation":"Random forests average many diverse trees. This reduces variance and improves generalization without requiring every individual tree to be simple."},
  {"topic":"Bagging and boosting","question":"(Select all that apply) Which statements correctly separate bagging from boosting?","options":[["a","Bagged learners can be trained mostly independently"],["b","Boosting adds learners one after another"],["c","Boosting needs every learner to be a deep tree"],["d","Bagging mainly aims to reduce variance"]],"correct":"a, b, d","explanation":"Bagging trains learners independently on resampled data and mainly reduces variance. Boosting builds learners sequentially so later learners address earlier errors; they do not all need to be deep trees."},
  {"topic":"Gradient boosting","question":"Your gradient-boosted model starts overfitting as you add trees. What's the usual way to make learning more gradual?","options":[["a","Decrease the learning rate"],["b","Increase the learning rate"],["c","Remove the loss function"],["d","Set every tree to max depth"]],"correct":"a","explanation":"A smaller learning rate reduces the contribution of each new tree. It is commonly paired with more trees and early stopping or validation-based tuning."},
  {"topic":"Naive Bayes","question":"Why is naive Bayes called 'naive'?","options":[["a","It assumes features are conditionally independent given the class"],["b","It assumes all classes are equally likely"],["c","It ignores the class labels during training"],["d","It only works with binary features"]],"correct":"a","explanation":"The naive assumption is conditional independence of features given the class. This is often unrealistic, but the model can still work well in some settings."},
  {"topic":"Model comparison","question":"(Select all that apply) Which model is the best?","options":[["a","XGBoost"],["b","XGBoost"],["c","XGBoost"],["d","XGBoost"]],"correct":"all","explanation":"There is no universally best model. Model choice depends on the data, task, validation design, computational constraints, and the scientific question."},
  {"topic":"Imbalanced classification","question":"Only 1% of your samples are positive. Which curve is usually more informative about performance on the positive class?","options":[["a","ROC, because it ignores class balance entirely so nothing can mislead you"],["b","Precision-recall, because precision stays sensitive to false positives even when negatives dominate"],["c","Neither, accuracy is enough here"],["d","ROC, because its AUC is always lower on imbalanced data"]],"correct":"b","explanation":"With a rare positive class, the precision-recall curve directly exposes the trade-off between finding positives and producing false positives among many negatives."},
  {"topic":"Hyperparameter tuning","question":"You tune hyperparameters with 5-fold CV and report the best CV score as your expected performance. Why is that optimistic?","options":[["a","You picked the configuration that maximized that very score, so the estimate is biased upward"],["b","Cross-validation always overestimates performance"],["c","Five folds are too few to compute an average"],["d","Tuning increases the number of observations"]],"correct":"a","explanation":"The best score was selected after trying multiple configurations. Use a separate test set or nested cross-validation to obtain a less biased estimate."},
  {"topic":"Hierarchical clustering","question":"You cut a hierarchical clustering dendrogram at a lower height. What happens?","options":[["a","You get fewer, larger clusters"],["b","You get more, smaller clusters"],["c","The clusters stay the same, only the labels change"],["d","The linkage method switches to single linkage"]],"correct":"b","explanation":"A lower cut height joins fewer branches together, so the result contains more clusters, each containing fewer observations on average."},
  {"topic":"Gaussian mixture models","question":"What is a key difference between a Gaussian mixture model fit with EM and K-means?","options":[["a","The GMM gives soft (probabilistic) assignments and can model different cluster shapes through covariances"],["b","K-means is supervised, the GMM is not"],["c","The GMM needs no initialization"],["d","K-means can model elliptical clusters, the GMM cannot"]],"correct":"a","explanation":"A Gaussian mixture model estimates component probabilities and covariance structures, allowing soft assignments and more flexible cluster geometries than standard K-means."},
  {"topic":"Curse of dimensionality","question":"You keep adding noisy features while the sample size stays fixed. What typically happens to distance-based methods like KNN?","options":[["a","Nearest and farthest neighbors become more clearly separated"],["b","Distances shrink to exactly zero"],["c","Distances between points become similar, so 'nearest' carries less information"],["d","Nothing, KNN is immune to extra features"]],"correct":"c","explanation":"In high dimensions, distances tend to concentrate and noisy coordinates dilute useful signal. The nearest neighbor may no longer be meaningfully closer than other points."},
  {"topic":"Permutation importance","question":"You shuffle one feature in the validation set and the score drops a lot. What does it suggest?","options":[["a","The feature is causally responsible for the outcome"],["b","The model relies heavily on that feature, though correlated features can share or hide importance"],["c","The feature should always be removed"],["d","The model is underfitting"]],"correct":"b","explanation":"A large permutation-importance drop indicates predictive reliance in that model and dataset. It does not prove causality, and correlated features can make importance difficult to interpret."}
];

const progressLabel = document.querySelector("#quiz-progress");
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
