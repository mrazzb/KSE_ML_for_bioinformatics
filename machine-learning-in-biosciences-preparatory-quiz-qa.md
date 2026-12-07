# Machine Learning in Biosciences: Preparatory Quiz

This short quiz revises selected ideas from Weeks 6–11.

---

## Question 1: Logits and Cross-Entropy Loss

When using PyTorch's `nn.CrossEntropyLoss` for multi-class classification, what should the final linear layer normally return?

- a) Raw, unnormalized logits for each class.

- b) Probabilities after an explicit `nn.Softmax()` layer.

- c) A single scalar containing the predicted class index.

- d) Binary labels encoded as strings.

**Correct Answer**: **a**

**Explanation**: `nn.CrossEntropyLoss` applies the required log-softmax operation internally in a numerically stable way. The model should therefore return raw logits rather than applying Softmax first.

**Incorrect-answer feedback**:

- **b)** Softmax is already included inside `CrossEntropyLoss`; applying it first is unnecessary and can reduce numerical stability.
- **c)** The final layer must provide one score per class, not a single already-decided class index.
- **d)** Class labels should be represented as integer targets or another supported encoded format, not strings returned by the model.

---

## Question 2: Object Detection Evaluation

What does Intersection over Union (IoU) measure when evaluating an object-detection prediction?

- a) The ratio of correctly classified pixels to all image pixels.

- b) The overlap between a predicted bounding box and a ground-truth bounding box.

- c) The number of convolutional filters used by the detector.

- d) The correlation between image brightness and object count.

**Correct Answer**: **b**

**Explanation**: IoU is the area of intersection divided by the area of union of two boxes. It measures how closely a predicted localization matches the annotated object, and is used when deciding whether a detection is a true positive.

**Incorrect-answer feedback**:

- **a)** Pixel accuracy evaluates segmentation or pixel classification, not bounding-box overlap.
- **c)** The number of filters describes model architecture and does not measure localization quality.
- **d)** Thats bad.

---

## Question 3: LSTM Memory and Gating

Why can an LSTM preserve useful information over longer sequences than a basic recurrent neural network?

- a) It replaces all sequential computation with a fixed PCA projection.

- b) It uses gated updates that regulate what information is forgotten, stored, and exposed.

- c) It guarantees that every token receives the same hidden-state vector.

- d) It removes the need for a loss function during training.

**Correct Answer**: **b**

**Explanation**: LSTM forget, input, and output gates control information flow through the cell state and hidden state. This helps reduce the loss of useful information during long sequences and improves gradient propagation compared with a simple RNN.

**Incorrect-answer feedback**:

- **a)** PCA is a dimensionality-reduction method and does not provide the recurrent memory mechanism of an LSTM.
- **c)** LSTM hidden states are input- and history-dependent; the same vector is not assigned to every token.
- **d)** LSTMs still require a task-specific loss function and gradient-based training.

---

## Question 4: Message Passing in Graph Neural Networks

What is the central operation performed during a message-passing layer of a graph neural network?

- a) It sorts all nodes alphabetically before fitting a linear model.

- b) It aggregates information from neighboring nodes and combines it with the node's current representation.

- c) It converts every graph into an unrelated image before training.

- d) It removes all edges so that every node is treated independently.

**Correct Answer**: **b**

**Explanation**: A message-passing layer updates each node using features from its local neighborhood, followed by a learnable transformation and usually a nonlinear activation. The graph structure determines which nodes can exchange information.

**Incorrect-answer feedback**:

- **a)** Node ordering is not the basis of graph learning; the connectivity structure determines the neighborhood.
- **c)** A graph neural network operates directly on graph nodes, edges, and features; conversion to an unrelated image is not required.
- **d)** Removing all edges would eliminate the neighborhood information that message passing is designed to use.

---

## Question 5: Scaffold Splitting in QSAR

Why is a scaffold split useful when evaluating a model intended to generalize to chemically novel compounds?

- a) It places structurally related molecular scaffolds in both training and test sets to maximize random similarity.

- b) It separates compounds according to core chemical structures, making the test set more representative of novel scaffolds.

- c) It removes all molecules containing rings before model training.

- d) It guarantees that every molecular descriptor has a Gaussian distribution.

**Correct Answer**: **b**

**Explanation**: Random splits can place close analogues in both training and test sets and produce optimistic estimates. Scaffold splitting reduces this structural overlap and better tests extrapolation to new chemical series.

**Incorrect-answer feedback**:

- **a)** Mixing related scaffolds across splits increases structural similarity and can make evaluation overly optimistic.
- **c)** Scaffold splitting does not remove ring-containing molecules; it groups compounds according to their core structures.
- **d)** The split strategy does not guarantee any particular statistical distribution for molecular descriptors.

---

## Question 6: Multimodal Fusion

Which statement correctly distinguishes early fusion from late fusion?

- a) Early fusion combines feature representations before prediction, whereas late fusion combines outputs from separate modality-specific models.

- b) Early fusion can only use images, whereas late fusion can only use gene-expression data.

- c) Late fusion requires all modalities to have identical numbers of input features.

- d) Early fusion does not require labels, whereas late fusion always uses unsupervised learning.

**Correct Answer**: **a**

**Explanation**: In early fusion, features such as expression and image embeddings are concatenated or jointly transformed before the prediction head. In late fusion, each modality has its own predictor and their probabilities or decisions are combined at the end.

**Incorrect-answer feedback**:

- **b)** Both early and late fusion can combine many types of modalities, including images, expression, molecular, and clinical data.
- **c)** Late-fusion models can use different feature dimensions because each modality has its own model.
- **d)** Xgboost????.

---
