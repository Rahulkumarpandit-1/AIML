# GRU (Gated Recurrent Unit)

## 1. What is GRU?

GRU stands for **Gated Recurrent Unit**. It is a type of Recurrent Neural Network (RNN) designed to learn sequential patterns and handle long-term dependencies.

A basic RNN can struggle to preserve useful information across many time steps because of the vanishing gradient problem.

LSTM addresses this using a cell state and three gates. GRU uses a simpler architecture with two gates and does not maintain a separate cell state.

GRU is commonly used for:
- Sentiment analysis
- Text classification
- Time-series forecasting
- Speech recognition
- Sequential sensor data

## 2. Why do we need GRU?

Consider a sentence:

"The food was not good."

A model must remember the word "not" when interpreting the word "good".

A basic RNN may struggle to preserve information from earlier words across a long sequence.

GRU uses gates to control how information from previous time steps and the current input is combined.

It can learn which information to retain and which new information to incorporate.

**Important:** GRU can help with long-term dependencies, but it does not guarantee perfect memory over arbitrarily long sequences.

## 3. GRU Architecture

GRU maintains one main state:

**Hidden State (hₜ)**

The hidden state:
- Stores information learned from the sequence so far.
- Is updated at each time step.
- Is passed to the next time step.
- Can be used to produce predictions.

Unlike LSTM, GRU does not maintain a separate cell state.

GRU uses two gates:

1. Update gate
2. Reset gate

It also calculates a candidate hidden state, which is used to update the current hidden state.

## 4. Update Gate

The update gate decides how much information from the previous hidden state should be retained and how much new candidate information should be used.

Formula:

zₜ = σ(Wz · [hₜ₋₁, xₜ] + bz)

Where:
- zₜ = update gate
- hₜ₋₁ = previous hidden state
- xₜ = current input
- Wz = learnable weights
- bz = learnable bias
- σ = sigmoid activation

The update gate produces values between 0 and 1.

Using the convention in the update equation below:

- zₜ close to 0: mostly retain the previous hidden state.
- zₜ close to 1: mostly use the candidate hidden state.

The update gate controls the balance between old and new information.

## 5. Reset Gate

The reset gate controls how much of the previous hidden state is used when calculating the candidate hidden state.

Formula:

rₜ = σ(Wr · [hₜ₋₁, xₜ] + br)

Where:
- rₜ = reset gate
- Wr = learnable weights
- br = learnable bias

The reset gate produces values between 0 and 1.

- Value close to 0: less previous hidden-state information is used to calculate the candidate.
- Value close to 1: more previous hidden-state information is used.

**Important:** The reset gate does not directly erase the entire hidden state. It controls the previous-state contribution to the candidate calculation.

## 6. Candidate Hidden State

The candidate hidden state represents the new information that GRU may incorporate into its state.

Formula:

h̃ₜ = tanh(Wh · [rₜ ⊙ hₜ₋₁, xₜ] + bh)

Where:
- h̃ₜ = candidate hidden state
- rₜ = reset gate
- hₜ₋₁ = previous hidden state
- xₜ = current input
- ⊙ = element-wise multiplication
- tanh = hyperbolic tangent activation

The reset gate first controls the previous hidden-state contribution. The candidate calculation then combines that information with the current input.

The tanh activation produces values between -1 and 1.

## 7. Updating the Hidden State

The final hidden state combines the previous hidden state and the candidate hidden state.

Formula:

hₜ = (1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ

There are two parts:

**Part 1: Previous information**

(1 - zₜ) ⊙ hₜ₋₁

The update gate determines how much previous hidden-state information is retained.

**Part 2: New information**

zₜ ⊙ h̃ₜ

The update gate determines how much candidate information is used.

### Numerical example

Suppose:

- Previous hidden state = 0.8
- Update gate = 0.6
- Candidate hidden state = 0.5

Previous information:

(1 - 0.6) × 0.8 = 0.32

New information:

0.6 × 0.5 = 0.30

Final hidden state:

hₜ = 0.32 + 0.30 = 0.62

The updated hidden state is 0.62.

This is a simplified scalar example. Real GRU calculations operate on vectors, with separate gate values for different hidden-state features.

## 8. Complete GRU Workflow

At each time step:

1. GRU receives the current input xₜ.
2. It receives the previous hidden state hₜ₋₁.
3. The update gate decides the balance between old and candidate information.
4. The reset gate controls how much previous-state information contributes to the candidate.
5. The candidate hidden state is calculated.
6. The update equation combines the previous state and candidate state.
7. The resulting hidden state becomes the input state for the next time step.

This process repeats for every time step in the sequence.

## 9. GRU in PyTorch

PyTorch provides GRU through:

`nn.GRU`

Example:

```python
import torch
from torch import nn

gru = nn.GRU(
    input_size=10,
    hidden_size=32,
    batch_first=True
)

x = torch.randn(64, 8, 10)

output, hidden = gru(x)

print(output.shape)
print(hidden.shape)
```

### Understanding the parameters

**input_size=10**

Each time step contains 10 input features.

For text, these features may be the dimensions of an embedding vector. For time-series data, they may be measured variables.

**hidden_size=32**

The hidden state contains 32 features.

**batch_first=True**

The input shape follows:

(batch_size, sequence_length, input_size)

### Understanding the input

Input shape:

(64, 8, 10)

This means:
- 64 sequences in the batch.
- 8 time steps in each sequence.
- 10 features at each time step.

### Understanding the output

For a one-layer, unidirectional GRU:

`output.shape` = (64, 8, 32)

It contains the hidden representation at every time step.

`hidden.shape` = (1, 64, 32)

It contains the final hidden state.

The first dimension represents the number of layers multiplied by the number of directions.

Unlike LSTM, GRU returns only one state tensor because it does not have a separate cell state.

## 10. Using GRU for Classification

For a sentiment-classification task, the data flow is:

Token IDs → Embedding → GRU → Final Hidden State → Linear Layer → Logits

Example:

```python
class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):
        embedded = self.embedding(x)

        output, hidden = self.gru(embedded)

        final_hidden = hidden[-1]

        logits = self.fc(final_hidden)

        return logits
```

### Understanding the data flow

**1. Embedding**

`embedded = self.embedding(x)`

Converts token IDs into dense numerical vectors.

**2. GRU**

`output, hidden = self.gru(embedded)`

Processes the sequence and returns:
- Output representations for every time step.
- Final hidden state.

**3. Final hidden state**

`final_hidden = hidden[-1]`

Selects the final hidden state from the last GRU layer.

For a one-layer, unidirectional GRU, its shape is:

(batch_size, hidden_size)

**4. Linear layer**

`logits = self.fc(final_hidden)`

Converts the final sequence representation into class scores.

For binary sentiment classification, the two output scores correspond to the two classes.

## 11. Why use the Final Hidden State?

Suppose a sentence contains five tokens:

"The movie was really good."

The GRU processes the tokens in order:

1. The
2. movie
3. was
4. really
5. good

The hidden state is updated after every token.

The final hidden state represents the information accumulated by the GRU after processing the complete sequence.

For sentence-level classification, we can use this final hidden state as the sentence representation.

For sequence-level tasks, such as predicting a label for every time step, we may use the full `output` tensor instead.

## 12. LSTM vs GRU

| Feature | LSTM | GRU |
|---|---|---|
| Full name | Long Short-Term Memory | Gated Recurrent Unit |
| Number of gates | Three | Two |
| States | Hidden and cell | Hidden only |
| Separate cell state | Yes | No |
| Architecture | More complex | Simpler |
| Parameters | Often more | Often fewer |
| Training speed | Can be slower | Can be faster |
| Long-term dependencies | Designed to handle them | Designed to handle them |

Neither model is always better.

The best choice depends on:
- Dataset
- Sequence length
- Task complexity
- Model size
- Training time
- Experimental results

## 13. GRU vs Basic RNN

| Basic RNN | GRU |
|---|---|
| Uses a hidden state | Uses a hidden state |
| No dedicated gates | Uses two gates |
| Can struggle with long-term dependencies | Better equipped to learn long-term dependencies |
| Simpler architecture | More complex than a basic RNN |

GRU uses gates to control information flow, making it more capable of retaining useful information across time steps.

## 14. Advantages of GRU

- Simpler architecture than LSTM.
- Does not require a separate cell state.
- Often has fewer parameters than an equivalent LSTM.
- Can learn long-term dependencies better than a basic RNN in many tasks.
- Can be used for text and time-series applications.

## 15. Limitations of GRU

- Still processes sequence steps recurrently.
- Can struggle with very long sequences.
- Performance depends on data and hyperparameters.
- May not outperform LSTM on every task.
- Requires sequential training and careful evaluation.

## 16. Key Points to Remember

- GRU stands for Gated Recurrent Unit.
- It is a gated type of RNN.
- It maintains one main hidden state.
- It does not maintain a separate cell state.
- The update gate balances previous and candidate information.
- The reset gate controls the previous-state contribution to the candidate.
- The candidate hidden state proposes new information.
- The final hidden state is passed to the next time step.
- PyTorch provides GRU through `nn.GRU`.

## 17. Final Summary

GRU is a recurrent neural network architecture that uses two gates to control information flow.

The reset gate controls how much previous hidden-state information contributes to the candidate state. The update gate controls how the previous state and candidate state are combined.

GRU is simpler than LSTM because it uses only one main state rather than separate hidden and cell states.

It is useful for sequential tasks such as sentiment classification and time-series forecasting.
