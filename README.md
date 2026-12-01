# llm-chat — a from-scratch LLaMA inference engine in Julia

Loads a `.gguf` file and generates text with **no external dependencies**
(only the Julia standard library: `LinearAlgebra`, `Mmap`, `Base.Threads`).

Target model: `Llama-3.2-1B-Instruct-Q8_0.gguf` (the `llama` architecture,
Q8_0-quantized weights).

## Run

```sh
julia run_single_prompt.jl [max_tokens]
```

Expected: ~11 tok/s decode on a 16-core CPU. Prefill is slower (~10 s) because
it dequantizes the weights on the fly (see "Performance notes").

## Layout

| File | What it does |
|------|--------------|
| `src/gguf.jl` | GGUF file parser: header, metadata (incl. arrays), tensor table. Weights are accessed zero-copy via `Mmap`. Tracks the **data-section offset** (tensor offsets are relative to it, not the file start). |
| `src/quants.jl` | Q8_0 / Q4_0 dequantization, a fused dequant-GEMV for decode, and `mm` which dispatches: matrix→(dequant + BLAS GEMM) for prefill, single-column→fused GEMV for decode. |
| `src/tokenizer.jl` | GPT-2-style BPE with byte-fallback, LLaMA pre-tokenization regex, and the exact Llama-3 chat template. |
| `src/model.jl` | The LLaMA forward pass: RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU MLP, residual wiring. |
| `src/sampler.jl` | temperature + top-k + top-p sampling. |
| `run.jl` | Driver: load, tokenize a chat prompt, prefill, then decode loop. |

## The pipeline

```
tokens ──> embedding lookup ──> N × [ RMSNorm→Attention(RoPE,GQA,KV) + RMSNorm→SwiGLU-MLP ]
       ──> final RMSNorm ──> logits = embdᵀ·x  (tied weights) ──> sample ──> repeat
```

## Key gotchas discovered while building this (all fixed)

1. **Tensor offsets are relative to the data section**, not the file start.
   The data section begins after the header+metadata+tensor-table, padded to
   `general.alignment`. Reading at the raw offset gives you the "GGUF" magic.
2. **GGUF arrays** store the element type *once*, then the count, then raw
   elements (no per-element type tag).
3. **Token IDs are 0-based; Julia is 1-based.** The embedding lookup needs
   `embd[id+1, :]` and the sampler must return `row-1`. An off-by-one here
   silently produces garbage text.
4. **The embedding matrix is `(vocab, n_embd)`**, so `logits = embd * x`
   (not `embd' * x`), and the embedding lookup is `embd[id, :]'`.
5. **Attention output is `V · Sᵀ`** where `S` is `(T, L)`. Writing `V * S`
   only "works" when `T == L` (prefill from an empty cache) and is wrong
   otherwise.
6. **Decode must use the GEMV path.** When `T=1` the activation is a
   `(n_embd, 1)` *matrix*; without special-casing it, you dequantize the whole
   weight matrix every step (9.5 s/token → 85 ms/token after the fix).
7. **BPE byte-fallback**: Llama stores tokens as *byte-representation* strings
   (space → `"Ġ"` U+0120, em-dash bytes → `"âĢĻ"`). Both tokenizing and
   detokenizing must go through the GPT-2 `bytes_to_unicode` table.
8. **The chat template** uses a *space* after `<|end_header_id|>` and nothing
   after `<|eot_id|>` (not newlines).

## Performance notes

- **Decode** is memory-bandwidth bound: each step streams the ~1.3 GB of
  quantized weights through the fused dequant-GEMV. `Threads.x`-style static
  chunking over output rows gets ~11 tok/s here.
- **Prefill** dequantizes each weight to `Float32` then uses BLAS GEMM. This
  is simple but re-dequantizes on every call; caching the dequantized weights
  would trade ~4.4 GB of RAM for a much faster prefill (left as an exercise).
- The dequant/GEMV kernels use `@simd`/`@inbounds`; a hand-vectorized or
  `VectorizationBase` kernel would push decode speed further.

## Verifying correctness

The Q8_0 dequantization and the layer-0 attention (RMSNorm, projections, RoPE,
GQA, scoring) were checked against an independent pure-Python reference
implementation and match to full float precision.
