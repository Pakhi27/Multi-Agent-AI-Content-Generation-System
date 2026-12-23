# Understanding Encoder‑Only Architectures in Transformers

## What is an Encoder‑Only Transformer?

An encoder‑only model consists of a deep stack of transformer encoder layers with no accompanying decoder stack. Each layer applies multi‑head self‑attention followed by a position‑wise feed‑forward network, and the output of the final encoder is taken directly as the model’s representation. Because there is no cross‑attention or autoregressive generation path, the architecture focuses solely on extracting contextual information from the input sequence.

In contrast, decoder‑only models (e.g., GPT‑style) use a single stack of self‑attention layers that predict the next token in a left‑to‑right fashion, while encoder‑decoder models (e.g., BERT‑to‑T5) combine an encoder that builds a bidirectional context with a decoder that attends to that context for sequence‑to‑sequence tasks such as translation. Encoder‑only networks therefore lack the causal masking and output generation mechanisms present in decoder‑only designs, and they do not perform the encoder‑decoder cross‑attention step used for conditional generation.

Typical use cases exploit the bidirectional context that encoders provide. Masked language modeling trains the model to predict randomly masked tokens, enabling rich contextual embeddings useful for downstream tasks. The same representations can be pooled or projected to produce sentence‑level embeddings for similarity search, clustering, or as inputs to downstream classifiers.

## Core Architecture of Encoder‑Only Models

Token embeddings translate each input token into a dense vector, and a sinusoidal or learned positional encoding is added to preserve order information. The summed vectors form the input to the first encoder layer, establishing a unified representation that combines lexical semantics with sequence position before any attention is applied.

Each encoder layer follows the same two‑step pattern. First, a multi‑head self‑attention block lets every token attend to all others, producing context‑aware vectors through scaled‑dot‑product attention across multiple heads. The attention output is then passed to a position‑wise feed‑forward network (FFN) consisting of two linear transformations with a non‑linear activation (typically GELU) in between. This repetition across layers enables the model to iteratively refine representations while mixing information from different positions and feature subspaces.

Residual connections add the layer’s input to its output before a layer‑normalization step, which normalizes across the hidden dimension. These shortcuts mitigate vanishing gradients and stabilize training by preserving the original signal while allowing the network to learn incremental adjustments. Layer normalization further ensures consistent activation scales, improving convergence speed and robustness.

The total number of stacked encoder layers—often referred to as the model’s depth—directly controls capacity and the effective receptive field. Deeper stacks can capture longer‑range dependencies and more abstract patterns, at the cost of increased compute and memory requirements. Consequently, selecting an appropriate stack depth balances performance against resource constraints.

## Why Choose Encoder‑Only? Benefits and Applications

Encoder‑only models read the entire input sequence simultaneously, allowing each token to attend to both its left and right neighbors. This bidirectional context captures dependencies that span the whole sentence, producing embeddings that encode richer semantic and syntactic information than the strictly left‑to‑right or right‑to‑left views used by decoder‑only architectures.

Because the encoder processes the whole text in a single forward pass, pre‑training objectives such as masked language modeling require only one traversal of the data. This eliminates the repeated autoregressive steps that dominate decoder training, cutting compute time and memory usage while still exposing the model to a diverse set of contextual patterns.

The resulting representations are especially powerful for token‑level and sentence‑level predictions. Tasks like text classification, named‑entity recognition, and sentence similarity can be solved by attaching a lightweight classifier or CRF head to the final hidden states, as demonstrated by models such as BERT and RoBERTa. Their strong performance stems from the ability to draw on full‑sentence context during both pre‑training and fine‑tuning.

At inference time, encoder‑only stacks require only a single pass through the network, followed by a trivial pooling or token‑wise readout. There is no need to generate output tokens step‑by‑step, which removes the recurrent decoding loop and its associated latency. Consequently, downstream services—search ranking, real‑time intent detection, or on‑device NLP—benefit from faster response times and lower resource footprints.

## Building a Minimal Encoder‑Only Model in PyTorch

Below is a compact, end‑to‑end implementation that follows the classic encoder‑only design used in BERT‑style models. The code is deliberately small so you can copy‑paste it into a notebook and run it on a CPU or GPU.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------------------------
# 1️⃣  Multi‑head self‑attention + Feed‑Forward
# -------------------------------------------------
class FeedForward(nn.Module):
    """Two‑layer MLP with GELU activation."""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return self.linear2(x)

# -------------------------------------------------
# 2️⃣  Single encoder layer (self‑attn → add‑norm → ff → add‑norm)
# -------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        # Self‑attention expects (L, N, E)
        attn_output, _ = self.self_attn(src, src, src, attn_mask=src_mask)
        src = self.norm1(src + self.dropout(attn_output))   # add‑norm 1
        ff_output = self.ff(src)
        src = self.norm2(src + self.dropout(ff_output))    # add‑norm 2
        return src

# -------------------------------------------------
# 3️⃣  Stacked encoder
# -------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4,
                 d_ff=512, num_layers=3, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, nhead, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.proj = nn.Linear(d_model, vocab_size)   # optional output head

    # -------------------------------------------------
    # 4️⃣  Forward: embeddings → mask → stacked layers → projection
    # -------------------------------------------------
    def forward(self, input_ids, attention_mask=None):
        """
        input_ids: (batch, seq_len) long tensor
        attention_mask: (batch, seq_len) where 0 = padding
        """
        # Convert to (seq_len, batch, d_model) for MultiheadAttention
        x = self.embed(input_ids).transpose(0, 1)

        # Build a key‑padding mask expected by MultiheadAttention
        if attention_mask is not None:
            # Invert mask: True where we want to ignore positions
            src_mask = ~attention_mask.bool()
        else:
            src_mask = None

        for layer in self.layers:
            x = layer(x, src_mask)

        # Back to (batch, seq_len, d_model) and project to vocab logits
        x = x.transpose(0, 1)
        logits = self.proj(x)
        return logits
```

**How it works**

1. **Imports** – `torch` and `torch.nn` give us tensors and the `MultiheadAttention` primitive.  
2. **EncoderLayer** – wraps self‑attention, two residual connections, layer‑norm, and a feed‑forward network.  
3. **Encoder** – stacks `num_layers` of `EncoderLayer` and adds an embedding layer plus an optional output projection.  
4. **Forward pass** – embeds token IDs, builds a padding mask, runs the stacked layers, and finally projects hidden states back to vocabulary logits.

You can instantiate the model with `model = Encoder(vocab_size=30522)` and feed it a batch of token IDs to obtain raw logits ready for a loss function such as `nn.CrossEntropyLoss`.

## Conclusion and Key Takeaways

Encoder‑only transformers concentrate all computation in a stack of self‑attention layers that read the entire input sequence in both directions. By discarding a separate decoder, they eliminate the autoregressive loop and the associated latency, making them ideal for tasks where a full representation of the text is needed up front.  

The design is highly modular: each layer consists of a self‑attention block, a feed‑forward network, and layer‑norm shortcuts. Because these components are independent, researchers can swap in alternative attention kernels, change the depth, or attach task‑specific heads without rewriting the core model. Such plug‑and‑play flexibility also speeds up prototyping across domains.  

This simplicity is the engine behind many state‑of‑the‑art language understanding systems—BERT, RoBERTa, DeBERTa, and their successors—all of which achieve top‑tier results on classification, question answering, and token‑level labeling benchmarks.  

Finally, a concise PyTorch sketch that builds a few encoder layers and attaches a classification head fits on a single screen, proving that experimenting with encoder‑only architectures is straightforward even for newcomers. The code runs in under a minute on a modest GPU, encouraging rapid iteration.
