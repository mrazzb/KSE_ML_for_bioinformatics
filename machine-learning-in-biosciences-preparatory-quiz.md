# Machine Learning in Biosciences: Preparatory Quiz

This short quiz revises selected ideas from Weeks 6–11.

---

## Question 1: Logits and Cross-Entropy Loss

When using PyTorch's `nn.CrossEntropyLoss` for multi-class classification, what should the final linear layer normally return?

- a) Raw, unnormalized logits for each class.

- b) Probabilities after an explicit `nn.Softmax()` layer.

- c) A single scalar containing the predicted class index.

- d) Binary labels encoded as strings.

---

## Question 2: Object Detection Evaluation

What does Intersection over Union (IoU) measure when evaluating an object-detection prediction?

- a) The ratio of correctly classified pixels to all image pixels.

- b) The overlap between a predicted bounding box and a ground-truth bounding box.

- c) The number of convolutional filters used by the detector.

- d) I dont know.

---

## Question 3: LSTM Memory and Gating

Why can an LSTM preserve useful information over longer sequences than a basic recurrent neural network?

- a) It replaces all sequential computation with a fixed PCA projection.

- b) It uses gated updates that regulate what information is forgotten, stored, and exposed.

- c) It guarantees that every token receives the same hidden-state vector.

- d) It removes the need for a loss function during training.

---

## Question 4: Message Passing in Graph Neural Networks

What is the central operation performed during a message-passing layer of a graph neural network?

- a) It sorts all nodes alphabetically before fitting a linear model.

- b) It aggregates information from neighboring nodes and combines it with the node's current representation.

- c) It converts every graph into an unrelated image before training.

- d) It removes all edges so that every node is treated independently.

---

## Question 5: Scaffold Splitting in QSAR

Why is a scaffold split useful when evaluating a model intended to generalize to chemically novel compounds?

- a) It places structurally related molecular scaffolds in both training and test sets to maximize random similarity.

- b) It separates compounds according to core chemical structures, making the test set more representative of novel scaffolds.

- c) It removes all molecules containing rings before model training.

- d) It guarantees that every molecular descriptor has a Gaussian distribution.

---

## Question 6: Multimodal Fusion

Which statement correctly distinguishes early fusion from late fusion?

- a) Early fusion combines feature representations before prediction, whereas late fusion combines outputs from separate modality-specific models.

- b) Early fusion can only use images, whereas late fusion can only use gene-expression data.

- c) Late fusion requires all modalities to have identical numbers of input features.

- d) XGboost.

---
