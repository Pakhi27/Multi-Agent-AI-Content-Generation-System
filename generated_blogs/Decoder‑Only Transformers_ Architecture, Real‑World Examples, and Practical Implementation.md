# Decoder‑Only Transformers: Architecture, Real‑World Examples, and Practical Implementation

## What are Decoder‑Only Transformers?

Decoder‑only Transformers consist of a single stack of self‑attention layers that operate under a **causal (autoregressive) mask**. The mask restricts each token to attend only to earlier positions, ensuring that future tokens are not visible during training ([alphaxiv.org](https://www.alphaxiv.org/abs/2307.06435)). This setup trains the model to predict the next token given the full left‑hand context.

During inference the model **generates text token‑by‑token**: the previously generated tokens are fed back into the same masked stack, the next token is sampled or selected, appended to the output, and the process repeats until a stop condition (e.g., end‑of‑sentence token) is reached. This autoregressive loop underlies chat‑style LLMs such as Llama, which rely exclusively on the decoder stack for both understanding and generation ([Wikipedia](https://en.wikipedia.org/wiki/Llama_(language_model))).

Compared with **encoder‑only** models (optimised for classification or embedding) and **encoder‑decoder** architectures (used for translation or summarisation), decoder‑only models omit a separate encoder component. By removing those layers they can achieve a lower overall parameter count for a given capacity, which often translates into better efficiency for pure generation tasks.

Typical use‑cases include chat agents, code completion, and any scenario where sequential text generation is the primary objective. Open‑source examples range from large systems like Llama to compact research prototypes such as the 326‑M‑parameter Lyra model ([GitHub](https://github.com/luka0x12/Lyra)).

## Key Architectural Building Blocks

**Token embeddings and positional encodings** – Input tokens are first mapped to dense vectors via a learned embedding matrix. Because the self‑attention mechanism lacks an inherent notion of order, a positional signal is added to each embedding. Most decoder‑only models use sinusoidal functions or learned vectors to encode absolute positions, allowing the network to distinguish “the first word” from “the tenth word” while keeping the representation size constant.

**Stacked self‑attention layers with causal masks** – The core of the decoder is a series of multi‑head self‑attention blocks. Each head projects the input into query, key, and value matrices, computes scaled dot‑product attention, and aggregates information from all preceding tokens. A causal mask (upper‑triangular matrix) zeroes out contributions from future positions, enforcing the autoregressive property required for generation tasks.

**Feed‑forward networks and layer normalization** – After attention, a position‑wise feed‑forward network (typically two linear layers with a non‑linear activation such as GELU) expands and contracts the hidden dimension, providing additional capacity for non‑linear transformations. Layer normalization is applied both before the attention sub‑layer and before the feed‑forward sub‑layer, stabilizing training by normalizing activations across the hidden dimension.

**Residual connections that enable deep stacking** – Each sub‑layer (attention and feed‑forward) is wrapped with a skip connection that adds the sub‑layer’s input to its output. These residual links preserve gradient flow, allowing models to be stacked dozens or hundreds of layers deep without vanishing‑gradient issues, which is essential for the large capacities seen in modern decoder‑only Transformers.

## Prominent Decoder‑Only Models in the Wild

- **LLaMA series** – Meta released an open‑source family of decoder‑only language models ranging from 7 B to 65 B parameters. The models are trained on a publicly available text mix and are distributed under a permissive license, which lets researchers fine‑tune or embed them in downstream systems. Their design emphasizes instruction‑following and chat‑style interactions, making them a common baseline for open‑source chat projects ([wikipedia.org](https://en.wikipedia.org/wiki/Llama_(language_model))).

- **GPT‑3/4 family** – OpenAI’s GPT‑3 (175 B parameters) and GPT‑4 are large autoregressive transformers that are accessed exclusively via API. GPT‑3 introduced few‑shot prompting, while GPT‑4 expands capacity and adds multimodal input handling. Both models serve as the backbone for many commercial chat‑bots and code‑generation tools, and their API‑first delivery model has become a de‑facto standard for deploying high‑capacity LLMs ([alphaxiv.org](https://www.alphaxiv.org/abs/2307.06435)).

- **Lyra** – Lyra is a 326 M‑parameter decoder‑only transformer released on GitHub. The repository includes training scripts, a pretrained checkpoint, and evaluation notebooks, providing a practical reference for developers experimenting with mid‑scale models. Its implementation showcases rotary positional embeddings and flash‑attention optimizations, enabling single‑GPU deployment for research and prototyping ([github.com](https://github.com/luka0x12/Lyra)).

## Operational Realities: Deploying Decoder‑Only Models at Scale

- **Latency vs. batch size trade‑offs and hardware acceleration**  
  Decoder‑only Transformers emit tokens one at a time, so inference latency grows roughly linearly with the generated length. Raising the batch size often boosts overall throughput on GPUs or TPUs, but larger batches can increase per‑request latency because the accelerator must hold a bigger attention matrix in memory. Practitioners usually tune batch size to meet a target service‑level objective, and they rely on mixed‑precision kernels and tensor‑core acceleration to shave a few milliseconds per token ([alphaxiv.org](https://www.alphaxiv.org/abs/2307.06435)).

- **Cost implications of inference on GPUs/TPUs**  
  Running a 7 B‑parameter decoder‑only model such as Llama ([Wikipedia](https://en.wikipedia.org/wiki/Llama_(language_model))) on an A100 GPU incurs non‑trivial hourly spend, and the expense scales with the number of concurrent users. Budget‑conscious deployments therefore monitor GPU utilization closely and consider model‑size reductions or instance‑type changes to keep costs in check.

- **Smaller open‑source variants and memory pressure**  
  Models like Lyra (~326 M parameters) require considerably less GPU memory than multi‑billion‑parameter counterparts, enabling inference on cheaper instance types while still delivering acceptable quality for many applications ([GitHub](https://github.com/luka0x12/Lyra)). This memory efficiency can translate into lower hourly cloud spend and higher instance density.

- **Monitoring for token‑level failures and hallucinations**  
  Real‑time logs should capture per‑token log‑probabilities or confidence scores; abrupt drops often precede nonsensical generations. Setting automated alerts that fire when the average log‑probability falls below a calibrated threshold helps surface hallucinations before they reach end users. Visual dashboards that overlay token‑level metrics on request traces make debugging reproducible.

- **Safe rollout strategies such as shadow testing**  
  Deploy new model versions in shadow mode: duplicate live traffic to the candidate model while the production model continues serving responses. Compare latency, token‑level quality metrics, and cost side‑by‑side, then promote the candidate once it meets predefined thresholds. This approach isolates regressions and provides a data‑driven safety net before a full rollout.

## Hands‑On: Building a Minimal Decoder‑Only Transformer in PyTorch

Below is a compact, end‑to‑end implementation that follows the classic decoder‑only design: token embeddings, sinusoidal positional encodings, a causal mask, a single `TransformerDecoderLayer`, and a stack that produces next‑token logits.

```python
import torch, math
import torch.nn as nn
import torch.nn.functional as F

# 1️⃣ Embedding + sinusoidal positional encoding
class EmbeddingPositional(nn.Module):
    def __init__(self, vocab_sz, d_model, max_len=512):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_sz, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        i = torch.arange(d_model).unsqueeze(0)
        angle = pos / (10000 ** (2 * (i // 2) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle[:, 0::2])
        pe[:, 1::2] = torch.cos(angle[:, 1::2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.tok_emb(x) + self.pe[:x.size(1)]

# 2️⃣ Causal mask (prevent attention to future tokens)
def causal_mask(seq_len, device):
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask

# 3️⃣ Single decoder layer with self‑attention
class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        att, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + att)
        ff = self.linear2(F.gelu(self.linear1(x)))
        return self.norm2(x + ff)

# 4️⃣ Stack of N decoder layers + output head
class MinimalDecoder(nn.Module):
    def __init__(self, vocab_sz, d_model=64, nhead=4, dim_ff=256, n_layers=2):
        super().__init__()
        self.emb = EmbeddingPositional(vocab_sz, d_model)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, nhead, dim_ff) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, vocab_sz)

    def forward(self, idx):
        x = self.emb(idx)
        mask = causal_mask(idx.size(1), idx.device)
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(x[:, -1, :])   # logits for next token
```

### Inference demo on a toy vocabulary

```python
vocab = {"<pad>":0, "hello":1, "world":2, "!":3}
inv_vocab = {i:s for s,i in vocab.items()}
model = MinimalDecoder(len(vocab))
model.eval()

prompt = torch.tensor([[vocab["hello"], vocab["world"]]])   # shape (1,2)
with torch.no_grad():
    logits = model(prompt)
    next_id = logits.argmax(dim=-1).item()
print("Next token:", inv_vocab[next_id])
```

The snippet shows how a minimal decoder‑only stack can be assembled, masked, and used to predict the following token in a sequence. Adjust `n_layers`, `d_model`, or `nhead` to explore scaling effects.

## Conclusion and Key Takeaways

Decoder‑only Transformers operate as pure autoregressive models: each token is generated conditioned on the full sequence of previously produced tokens, and the architecture consists of a single stack of self‑attention and feed‑forward layers. This simplicity eliminates the encoder‑decoder cross‑attention overhead, making the model easier to train, scale, and deploy.

Real‑world examples demonstrate the impact of this design. Meta’s LLaMA family ([Wikipedia](https://en.wikipedia.org/wiki/Llama_(language_model))) powers a broad range of conversational agents and code assistants, while community projects such as Lyra—a 326 M‑parameter decoder‑only model trained on code and text—showcase how modest resources can still yield useful language capabilities ([GitHub](https://github.com/luka0x12/Lyra)). Both illustrate that the autoregressive stack can dominate diverse downstream tasks without the complexity of encoder‑decoder hybrids.

Despite their elegance, operational challenges remain. Large decoder‑only models demand massive memory for the KV cache during inference, and latency can spike when batch sizes vary. Managing token‑level attention windows, checkpoint sharding, and quantization becomes essential to keep costs tractable. A lightweight implementation—minimal layers, efficient caching, and optional mixed‑precision—offers a practical path for production teams, delivering the expressive power of decoder‑only Transformers while staying within real‑world resource constraints.
