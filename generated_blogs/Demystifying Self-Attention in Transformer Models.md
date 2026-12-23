# Demystifying Self-Attention in Transformer Models


<p align="center">
  <img src="images/hero_self_attention.png" width="600"/>
</p>
<p align="center"><em>A visual metaphor for self-attention in transformer models</em></p>



## Introduction to Self-Attention

Traditional NLP pipelines relied on recurrent networks (RNNs, LSTMs) or convolutional layers to propagate information across a sequence. RNNs process tokens one step at a time, maintaining a hidden state that must be updated sequentially; this limits throughput and makes gradient flow across many timesteps fragile. Convolutional models capture local patterns with fixed‑size kernels, but expanding the receptive field requires stacking many layers, which inflates depth and memory usage.

Language understanding often hinges on relationships between words that are far apart—coreference, negation, or discourse cues can span dozens of tokens. Capturing such long‑range dependencies with RNNs demands many recurrent steps, while CNNs need deep stacks to enlarge the effective context window, both of which increase latency and risk vanishing gradients.

Self‑attention replaces recurrence and locality with a content‑based weighting scheme that directly links every token to every other token in the same layer. Because each token’s attention scores are computed independently of sequence order, the entire matrix of interactions can be evaluated in parallel on modern hardware. This parallelism dramatically speeds up training and inference, while preserving the ability to model arbitrarily distant relationships in a single pass.

## Core Mechanics of Self-Attention

**Queries, keys, and values** are obtained by applying three independent linear projections to the same input embedding matrix **X** ∈ ℝ^{N×d_model}. Each projection uses a learned weight matrix:  

- **Q = XW_Q**, **K = XW_K**, **V = XW_V**, where W_Q, W_K, W_V ∈ ℝ^{d_model×d_k}.  
These transformations map the original token representations into three distinct subspaces that the model can compare (queries/keys) and aggregate (values).

**Dot‑product similarity and scaling**: For every query vector q_i, the similarity to each key vector k_j is computed as the inner product q_i·k_j. Collecting all pairwise products yields the score matrix **S = QKᵀ** ∈ ℝ^{N×N}. Because the magnitude of dot products grows with the dimensionality d_k, the scores are divided by √d_k, producing **Ŝ = S / √d_k**. This scaling stabilizes gradients and prevents the softmax from saturating.

**Softmax conversion to attention weights**: The scaled scores are passed through a row‑wise softmax: **A = softmax(Ŝ)**. Each row of A now sums to 1, turning raw similarities into a probability distribution over tokens. The resulting attention weights dictate how much each value vector contributes to the final representation of a token: **Z = AV**, where Z contains the context‑aware outputs. This three‑step pipeline—linear projections, scaled dot‑product, softmax weighting—forms the computational core of self‑attention.

## Mathematical Formulation

The core of self‑attention is expressed as a single matrix equation:  

$$
\text{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

* **$Q$ (queries)** – a matrix of shape $(n, d_k)$ where each row encodes the current token’s request for information.  
* **$K$ (keys)** – a matrix of shape $(n, d_k)$ containing a learned representation of every token that can be attended to.  
* **$V$ (values)** – a matrix of shape $(n, d_v)$ holding the content that will be aggregated once attention weights are computed.  

The product $QK^{\top}$ yields an $(n, n)$ similarity matrix; each entry measures how much token *i* should attend to token *j*. Dividing by $\sqrt{d_k}$ normalizes the dot‑product magnitude, preventing the softmax from saturating when $d_k$ is large. The softmax converts similarities into a probability distribution across all positions, and the final multiplication with $V$ produces a weighted sum of value vectors for each token.

### Multi‑Head Extension  

Instead of a single $(Q,K,V)$ triple, the model computes **$h$** parallel heads:

$$
\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O,
\qquad
\text{head}_i=\operatorname{softmax}\!\left(\frac{Q_iK_i^{\top}}{\sqrt{d_k}}\right)V_i
$$

Each head uses its own learned projections $W_i^Q, W_i^K, W_i^V$, allowing the network to attend to different subspaces of the data simultaneously. By concatenating the results, the transformer captures a richer set of relationships—e.g., syntactic dependencies in one head and semantic similarity in another—thereby boosting representation power without increasing the per‑head dimensionality.

## Hands‑On: Implementing Scaled Dot‑Product Self‑Attention in PyTorch

First, create dummy query, key, and value tensors. The shapes follow the usual `(batch, seq_len, dim)` convention, and we scale the embedding dimension by `sqrt(d_k)` later.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

batch_size, seq_len, d_k = 2, 4, 8
Q = torch.randn(batch_size, seq_len, d_k)   # queries
K = torch.randn(batch_size, seq_len, d_k)   # keys
V = torch.randn(batch_size, seq_len, d_k)   # values
```

Next, compute the raw attention scores with a scaled dot‑product, then turn them into probabilities using softmax. The scaling factor `sqrt(d_k)` stabilizes gradients for large dimensions.

```python
# (batch, seq_len, d_k) @ (batch, d_k, seq_len) -> (batch, seq_len, seq_len)
scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
attn_weights = F.softmax(scores, dim=-1)      # softmax over the key dimension
```

Finally, weight the values by the attention distribution to obtain the context vectors.

```python
# (batch, seq_len, seq_len) @ (batch, seq_len, d_k) -> (batch, seq_len, d_k)
context = torch.matmul(attn_weights, V)
```

To reuse this logic, encapsulate it in an `nn.Module`. The module accepts `Q`, `K`, and `V` tensors and returns the attention output.

```python
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.scale = torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

    def forward(self, Q, K, V):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, V)

# usage
attention = ScaledDotProductAttention(d_k)
output = attention(Q, K, V)   # shape: (batch, seq_len, d_k)
```

## Conclusion and Key Takeaways

Self‑attention replaces recurrence with parallel, context‑aware weighting. Instead of processing tokens sequentially, each token simultaneously attends to every other token, computing a weighted sum of their representations. This eliminates the need for hidden states that depend on previous time steps, allowing modern hardware to exploit batch parallelism and dramatically reduce training latency for long sequences.

Its mathematical simplicity enables efficient scaling to massive models. The core operation—matrix multiplications of the query, key, and value tensors—maps directly onto dense linear algebra kernels that are highly optimized on GPUs and TPUs. Because the cost grows quadratically with sequence length but only linearly with model depth, architects can increase depth and width without redesigning the underlying algorithm, a key factor behind the rapid growth of model sizes in recent years.

Understanding the query‑key‑value flow is essential for debugging and extending transformers. By tracing how queries are matched against keys to produce attention scores, and how those scores weight the values, developers can spot mis‑shaped tensors, vanishing gradients, or unexpected attention patterns. This insight also guides modifications such as sparse attention masks, multi‑head configurations, or custom similarity functions, ensuring that extensions preserve the core self‑attention dynamics while tailoring behavior to new tasks.
