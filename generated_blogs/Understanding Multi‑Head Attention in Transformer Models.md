# Understanding Multi‑Head Attention in Transformer Models

## Introduction to Multi‑Head Attention

Self‑attention lets each token attend to every other token in a sequence, producing a weighted sum of value vectors based on similarity scores between query and key vectors. This mechanism captures pairwise relationships, enabling the model to learn context‑dependent representations without recurrence.

A single attention head, however, has limited expressive power. It computes one set of query/key/value projections, so all attention patterns must be expressed through the same linear subspace. Complex linguistic phenomena—such as syntactic dependencies, coreference, and positional cues—often require distinct similarity metrics. With only one head, the model must compromise, leading to blurred or conflated attention maps that struggle to represent multiple patterns simultaneously.

Multiple heads solve this by learning several independent query/key/value projections in parallel. Each head attends with its own learned subspace, allowing the transformer to capture diverse relational patterns—e.g., one head may focus on local n‑gram cohesion while another tracks long‑range dependencies. The concatenated outputs are then linearly mixed, preserving the richness of each perspective while keeping the overall computational cost comparable to a single head of larger dimensionality. This parallelism is the core reason multi‑head attention yields more robust and nuanced token representations.

## How Multi‑Head Attention Extends Self‑Attention

In a vanilla self‑attention layer, a single set of linear projections transforms the input tokens into queries, keys, and values. Multi‑head attention replaces this monolithic projection with *h* parallel heads, each learning its own projection matrices $W_i^Q, W_i^K, W_i^V$. By doing so, every head operates on a distinct sub‑space of the original embedding space, allowing the model to capture multiple relational patterns simultaneously.

Because each head attends independently, one head may specialize in syntactic cues such as part‑of‑speech or dependency relations, while another head focuses on semantic aspects like coreference or topical similarity. This division of labor emerges naturally during training: gradients push each head toward features that reduce the overall loss, resulting in a diverse set of linguistic detectors without explicit supervision.

After each head computes its attention output, the *h* results are concatenated and passed through a final linear layer. The concatenation stitches together the complementary information gathered by the individual heads, yielding a richer, more expressive representation than a single‑head alternative. This composite vector can encode both fine‑grained word order and high‑level meaning, which is why multi‑head attention has become a cornerstone of modern transformer architectures.

## Mathematical Formulation

Multi‑head attention begins by projecting the input sequence matrix **X** (shape *n × d_model*) into separate query, key, and value spaces for each head *i* (where *i* ∈ {1,…,h}). The linear projections are expressed as  

$$
Q_i = X W_i^{Q}, \qquad
K_i = X W_i^{K}, \qquad
V_i = X W_i^{V},
$$

with $W_i^{Q}, W_i^{K}, W_i^{V} \in \mathbb{R}^{d_{\text{model}} \times d_k}$. Here $d_k = d_{\text{model}}/h$ ensures that the concatenated heads recover the original dimensionality.

Each head then performs scaled dot‑product attention independently. The attention scores are computed by the dot product of queries and keys, scaled by $\sqrt{d_k}$ to stabilize gradients, followed by a softmax to obtain a probability distribution over the sequence positions:

$$
A_i = \operatorname{softmax}\!\left(\frac{Q_i K_i^{\top}}{\sqrt{d_k}}\right) V_i.
$$

The result $A_i$ has shape *n × d_k* and captures the context‑aware representation for head *i*.

Finally, the outputs of all heads are concatenated along the feature dimension and passed through a learned output projection matrix $W^{O} \in \mathbb{R}^{hd_k \times d_{\text{model}}}$:

$$
\text{MultiHead}(X) = \operatorname{Concat}(A_1, \dots, A_h)\, W^{O}.
$$

This formulation allows the model to attend to information from multiple representation subspaces simultaneously, enriching the learned contextual embeddings.

## Implementing Multi‑Head Attention in PyTorch

Below is a minimal, end‑to‑end implementation that follows the three core steps of multi‑head attention.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 1️⃣ Define linear layers for Q, K, V projections per head.
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Final linear layer that mixes the concatenated heads.
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, query, key, value, mask=None):
        B, T, _ = query.size()

        # Project inputs.
        Q = self.q_proj(query)   # (B, T, embed_dim)
        K = self.k_proj(key)
        V = self.v_proj(value)

        # Reshape for multi‑head: (B, num_heads, T, head_dim)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 2️⃣ Compute scaled dot‑product attention using softmax.
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)               # (B, num_heads, T, T)

        # Apply attention weights to values.
        context = torch.matmul(attn, V)                 # (B, num_heads, T, head_dim)

        # 3️⃣ Concatenate head outputs and apply the final projection matrix.
        context = context.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.out_proj(context)                    # (B, T, embed_dim)
        return out
```

* **Linear projections**: `q_proj`, `k_proj`, and `v_proj` map the input embedding to separate query, key, and value spaces for each head.  
* **Scaled dot‑product**: The matrix multiplication `Q·Kᵀ` is scaled by `√head_dim` and passed through `torch.nn.functional.softmax` to obtain attention weights.  
* **Concatenation & final projection**: After weighting the values, the per‑head results are reshaped back, concatenated along the feature dimension, and transformed by `out_proj` to produce the layer’s output.  

This snippet can be dropped into any transformer‑style model and run as‑is.

## Conclusion & Key Takeaways

- **Diverse relational patterns:** By running several attention heads in parallel, a transformer can attend to different token relationships at the same time—syntactic dependencies, long‑range co‑references, or positional cues. Each head learns its own projection of queries, keys, and values, so the model aggregates multiple perspectives without increasing depth.  

- **Simple yet powerful math:** The core operation is still a scaled dot‑product followed by a softmax, repeated across heads and then concatenated. This uniform structure keeps the implementation lightweight while the linear projections and the number of heads scale linearly with model size, allowing the architecture to grow from a few hundred to billions of parameters without changing the underlying formula.  

- **Straightforward implementation:** In practice, multi‑head attention is a few matrix multiplications and a reshape, wrapped in a single module in most deep‑learning libraries. Because the API mirrors that of single‑head attention, developers can drop it into existing pipelines with minimal code changes, which is why it has become a default component in modern NLP models.
