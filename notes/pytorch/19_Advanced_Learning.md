# 19. Advanced Learning

# 1. Self-Supervised Learning

## What is Self-Supervised Learning?

Self-Supervised Learning (SSL) is a machine learning approach in which a model learns from unlabelled data by generating its own training targets from the data.

Instead of requiring humans to manually label every example, the model learns through tasks constructed from the original data.

Example:

Original sentence:
`Machine learning helps computers learn patterns.`

Input:
`Machine learning helps computers [MASK] patterns.`

Target:
`learn`

The model learns to predict the missing word using the surrounding context.

## How It Works

1. Collect unlabelled data.
2. Create a learning task from the data.
3. Generate training targets automatically.
4. Let the model make predictions.
5. Calculate the loss.
6. Update model parameters through backpropagation.

## Examples

| Method | Learning task |
|---|---|
| Masked Language Modeling | Predict hidden words |
| Next-token prediction | Predict the next token |
| Image reconstruction | Predict missing image portions |
| Rotation prediction | Predict an image's rotation |

## Pretext Task

A pretext task is an artificial learning task created from the original data to help a model learn useful patterns.

Examples:
- Predict a hidden word.
- Predict the next token.
- Reconstruct missing image regions.
- Predict an image transformation.

## Pretraining and Fine-Tuning

**Pretraining:** Train a model on a large amount of data using a self-supervised objective.

**Fine-tuning:** Adapt the pretrained model to a specific task using task-specific training data, often labelled.

Example:

```text
Large unlabelled dataset
          ↓
Self-supervised pretraining
          ↓
Pretrained model
          ↓
Fine-tuning with labelled data
          ↓
Specific prediction task
```

Fine-tuning is training, not testing. Testing evaluates performance on separate, unseen data.

## Benefits

- Uses large amounts of unlabelled data.
- Reduces dependence on manual labelling.
- Learns useful patterns and features.
- Provides a useful starting point for downstream tasks.

# 2. Contrastive Learning

## What is Contrastive Learning?

Contrastive Learning is a representation-learning technique in which a model learns by comparing examples.

Its objective is to:
- Bring positive pairs closer in representation space.
- Push negative pairs farther apart.

## Positive and Negative Pairs

**Positive pair:** Two related views of the same underlying example.

Example:
Two different augmented crops of the same original dog image.

**Negative pair:** Two examples treated as unrelated by the training objective.

Example:
A dog image and an unrelated car image.

Important: Two different photographs of dogs are not automatically positive pairs. Some contrastive methods treat different instances as negatives even when they belong to the same category.

## Encoder

An encoder is a neural network that converts raw input into a numerical representation called an embedding.

Example:

```text
Input image
     ↓
CNN Encoder
     ↓
Numerical embedding
[0.21, 0.75, -0.32, 0.48]
```

The embedding contains information learned from the input.

## Contrastive Loss

Contrastive loss encourages:
- Positive pairs to have similar representations.
- Negative pairs to have dissimilar representations.

The model updates its parameters to improve these relationships.

## Projection Head

A projection head is a small neural network placed after the encoder.

Its purpose is to transform the encoder's representation into a space suitable for contrastive training.

```text
Input
  ↓
Encoder
  ↓
Representation
  ↓
Projection Head
  ↓
Projected Representation
  ↓
Contrastive Loss
```

After pretraining, the projection head is often discarded, while the encoder is reused for downstream tasks.

# 3. SimCLR

## What is SimCLR?

SimCLR is a framework for self-supervised contrastive visual representation learning.

It learns useful visual representations by comparing different augmented views of images.

## SimCLR Workflow

### Step 1: Generate augmented views

Take an original image and create two different views using transformations such as:
- Random cropping
- Colour distortion
- Gaussian blur
- Horizontal flipping

Both views form a positive pair.

### Step 2: Encoder

Pass both views through the same encoder to generate representations.

The encoder weights are shared.

### Step 3: Projection Head

Pass both representations through a projection head.

### Step 4: Contrastive Loss

Use NT-Xent loss to compare positive and negative examples.

### Step 5: Update Parameters

Backpropagation and an optimizer update the encoder and projection-head parameters.

## Batch Negatives

SimCLR uses other augmented views in the batch as negative examples.

For example:

32 original images × 2 augmented views = 64 views.

For each view:
- One other view from the same original image is positive.
- The remaining views from other original images are negatives.

## NT-Xent Loss

NT-Xent stands for Normalized Temperature-scaled Cross Entropy Loss.

It is the contrastive loss used in SimCLR.

It helps the model identify the positive view among other examples using similarity scores.

## Temperature Parameter

Represented by the symbol τ (tau).

Temperature controls the sharpness of the probability distribution:

- Lower temperature: sharper distribution, emphasizing differences in similarity scores.
- Higher temperature: softer distribution, reducing that emphasis.

## After SimCLR Pretraining

The encoder is commonly reused for downstream tasks.

```text
Unlabelled images
       ↓
SimCLR pretraining
       ↓
Trained encoder
       ↓
Add task-specific layer
       ↓
Fine-tuning
       ↓
Image classification
```

# 4. Representation Learning

## What is Representation Learning?

Representation Learning is an approach in which a model automatically learns useful features or representations from raw data.

Instead of requiring humans to manually design every feature, the model learns useful patterns during training.

## Encoder and Representation

An encoder converts raw input into a numerical vector.

Example:

```text
Image
  ↓
Neural Network Encoder
  ↓
Learned Representation
[0.21, 0.75, -0.32, 0.48]
```

Individual embedding values usually do not have simple human-readable meanings.

## Features vs Representations

**Features:** Characteristics or measurable properties of data.

Examples:
- Image colour
- Texture
- Edges
- Shape

**Representation:** A numerical description of the input that combines useful information learned by the model.

## Feature Engineering vs Representation Learning

| Feature Engineering | Representation Learning |
|---|---|
| Humans manually design or extract features | Model learns representations automatically |
| Uses domain knowledge | Learns patterns during training |
| Features are explicitly calculated or selected | Representations are learned through optimization |
| Common in traditional ML | Common in deep learning |

A label is different from a feature. A label is the target to predict, such as Cat or Dog.

## Approaches to Representation Learning

| Approach | How it learns representations |
|---|---|
| Supervised learning | Learns features useful for labelled prediction tasks |
| Self-supervised learning | Learns using targets generated from the data |
| Contrastive learning | Learns by comparing positive and negative examples |
| Autoencoders | Learn representations by reconstructing input data |

Self-supervised and contrastive learning are approaches that can be used to learn representations.

## Applications

- Image classification
- Image retrieval
- Clustering
- Object detection
- Text understanding
- Similarity search

# 5. Overall Relationship

```text
Representation Learning
        |
        |-- Supervised Learning
        |
        |-- Self-Supervised Learning
                 |
                 |-- Masked Prediction
                 |
                 |-- Contrastive Learning
                          |
                          |-- SimCLR
                          |
                          |-- NT-Xent Loss
```

# 6. Key Differences

| Concept | Main purpose |
|---|---|
| Self-Supervised Learning | Generate training targets from data |
| Contrastive Learning | Compare related and unrelated examples |
| SimCLR | Framework implementing contrastive learning |
| Encoder | Convert input into a representation |
| Projection Head | Transform representations for contrastive training |
| NT-Xent | Contrastive loss used by SimCLR |
| Representation Learning | Learn useful numerical descriptions of data |

# 7. Important Takeaways

1. Self-supervised learning learns from unlabelled data using automatically generated targets.
2. Pretraining learns general patterns; fine-tuning adapts the model to a specific task.
3. Contrastive learning brings positive pairs closer and separates negative pairs.
4. SimCLR uses two augmented views of each image.
5. NT-Xent is the contrastive loss used in SimCLR.
6. The encoder is commonly reused after contrastive pretraining.
7. Representation learning is the broader concept of automatically learning useful data representations.