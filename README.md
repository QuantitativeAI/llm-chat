# llm-chat — a from-scratch llama / Qwen2 inference engine in Julia

Loads a `.gguf` file and generates text with **no external dependencies**
(only the Julia standard library: `LinearAlgebra`, `Mmap`, `Base.Threads`, `TOML`).

Target models: `Llama-3.2-1B-Instruct-Q8_0.gguf` (llama) and
`Qwen2-1.5B-Instruct-Q8_0.gguf` (qwen2).

The whole point of this project is to understand the core steps of LLM Inference. It is not supposed to be super performant or replace anything. Just hopefully help someone understand how an LLM answers your prompt.

## Run

```sh
# Default (Llama config from config.toml)
julia run_single_prompt.jl [max_tokens]

# Qwen2 model
julia run_single_prompt.jl --config config.qwen2.toml

# Override model path directly
julia run_single_prompt.jl --path /path/to/model.gguf --max-tokens 512

# Override sampling params
julia run_single_prompt.jl --temperature 0.5 --top-k 30 --top-p 0.95
```

## Model support

| Feature                       | Llama 3.x   | Qwen2           |
| ----------------------------- | ----------- | --------------- |
| Architecture                  | ✅           | ✅               |
| GQA attention                 | ✅           | ✅               |
| SwiGLU MLP                    | ✅           | ✅               |
| RMSNorm                       | ✅           | ✅               |
| RoPE (configurable base/dim)  | ✅           | ✅               |
| QK-Norm (Qwen2.5)             | ✅           | ✅               |
| Chat template                 | Llama-3 (`< | start_header_id |
| BPE tokenizer (byte-fallback) | ✅           | ✅               |
| Q8_0 / Q4_0 quantization      | ✅           | ✅               |
| F32 / F16 weights             | ✅           | ✅               |

The forward pass is architecture-agnostic: both Llama and Qwen2 use the same
decoder-block layout (GQA + SwiGLU). The only differences are in metadata
(keys under `llama.*` vs `qwen2.*`) and the chat template.

## Layout

| File                   | What it does                                                                                                                              |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `src/config.jl`        | `ModelConfig` struct, `load_config()` (TOML), `apply_overrides()` for CLI.                                                                |
| `src/gguf.jl`          | GGUF file parser: header, metadata (incl. arrays), tensor table. Weights are accessed zero-copy via `Mmap`.                               |
| `src/quants.jl`        | Q8_0 / Q4_0 dequantization, fused dequant-GEMV for decode, `mm` dispatch.                                                                 |
| `src/tokenizer.jl`     | GPT-2 BPE with byte-fallback, LLaMA pre-tokenization regex, Llama-3 and Qwen2 chat templates.                                             |
| `src/model.jl`         | The decoder forward pass: RMSNorm, RoPE, GQA with KV cache, SwiGLU MLP, residual wiring. Supports both `llama` and `qwen2` architectures. |
| `src/sampler.jl`       | temperature + top-k + top-p sampling.                                                                                                     |
| `run_single_prompt.jl` | Driver: load, tokenize a chat prompt, prefill, decode.                                                                                    |
| `run_multi_prompt.jl`  | Multi-turn variant.                                                                                                                       |
| `config.toml`          | Default config (Llama).                                                                                                                   |
| `config.qwen2.toml`    | Qwen2 config.                                                                                                                             |

## CLI arguments

| Flag                   | Type    | Description                        |
| ---------------------- | ------- | ---------------------------------- |
| (positional)           | Int     | `max_tokens`                       |
| `--path FILE`          | String  | Model GGUF path (overrides config) |
| `--config FILE`        | String  | Alternate config TOML file         |
| `--max-tokens N`       | Int     | Max decode tokens                  |
| `--max-seq N`          | Int     | Max context length                 |
| `--temperature F`      | Float32 | Sampling temperature               |
| `--top-k N`            | Int     | Top-k filtering                    |
| `--top-p F`            | Float32 | Top-p (nucleus) filtering          |
| `--chat-template NAME` | Symbol  | `llama3` (default) or `qwen2`      |

## Config TOML format

```toml
model_path  = "/path/to/model.gguf"
max_seq     = 2048
temperature = 0.8
top_k       = 40
top_p       = 0.9
max_tokens  = 256
arch        = "llama"          # auto-detected from GGUF; override here if needed
chat_template = "llama3"       # "llama3" or "qwen2"
```

## The pipeline

```
tokens ──> embedding lookup ──> N × [ RMSNorm→Attention(RoPE,GQA,KV) + RMSNorm→SwiGLU-MLP ]
       ──> final RMSNorm ──> logits = embdᵀ·x  (tied weights) ──> sample ──> repeat
```

## Key gotchas discovered while building this (all fixed)

1. **Tensor offsets are relative to the data section**, not the file start.
2. **GGUF arrays** store the element type *once*, then the count, then raw elements.
3. **Token IDs are 0-based; Julia is 1-based.**
4. **The embedding matrix is `(vocab, n_embd)`**, so `logits = embd * x`.
5. **Attention output is `V · Sᵀ`** where `S` is `(T, L)`.
6. **Decode must use the GEMV path** — otherwise you dequantize the whole weight
   matrix every step (9.5 s/token → 85 ms/token).
7. **BPE byte-fallback**: both tokenizing and detokenizing must go through the
   GPT-2 `bytes_to_unicode` table.
8. **Chat templates differ**: Llama-3 uses `<|start_header_id|>` / `<|eot_id|>`,
   Qwen2 uses `system\n` / ``.

## Performance notes

- **Decode** is memory-bandwidth bound: each step streams the ~1.3 GB of
  quantized weights through the fused dequant-GEMV. `Threads.x`-style static
  chunking over output rows gets ~11 tok/s on a 16-core CPU.
- **Prefill** dequantizes each weight to `Float32` then uses BLAS GEMM.
- The dequant/GEMV kernels use `@simd`/`@inbounds`.

## Verifying correctness

The Q8_0 dequantization and the layer-0 attention (RMSNorm, projections, RoPE,
GQA, scoring) were checked against an independent pure-Python reference
implementation and match to full float precision.
