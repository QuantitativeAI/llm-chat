module Model

using LinearAlgebra
using ..GGUF
import ..Quants: AbstractWeight, F32Weight, QuantWeight, dequantize, mm

export LLaMACfg, LLaMAModel, KVCache, load_model, forward

# ---------------------------------------------------------------------------
# config + model containers
# ---------------------------------------------------------------------------

struct LLaMACfg
    n_layers::Int
    n_embd::Int
    n_head::Int
    n_kv_head::Int
    head_dim::Int
    ffn_dim::Int
    vocab_size::Int
    rms_eps::Float32
    rope_base::Float32
    rope_dim::Int
end

struct LLaMAModel
    cfg::LLaMACfg
    w::Dict{String,AbstractWeight}
    embd::Matrix{Float32}      # (vocab, n_embd), dequantized & cached
    outd::Matrix{Float32}      # (vocab, n_embd); == embd when weights are tied
    rope_cos::Matrix{Float32}  # (rope_dim/2, max_seq)
    rope_sin::Matrix{Float32}
    max_seq::Int
end

mutable struct KVCache
    k::Vector{Matrix{Float32}}  # per layer: (n_kv_head*head_dim, max_seq)
    v::Vector{Matrix{Float32}}
    pos::Int                    # number of cached positions
    function KVCache(cfg::LLaMACfg, max_seq::Int)
        d = cfg.n_kv_head * cfg.head_dim
        new([Matrix{Float32}(undef, d, max_seq) for _ in 1:cfg.n_layers],
            [Matrix{Float32}(undef, d, max_seq) for _ in 1:cfg.n_layers], 0)
    end
end

# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

function load_model(g::GGUFFile; max_seq = 2048)
    md = g.metadata
    @assert get(md, "general.architecture", nothing) == "llama" ||
        error("only the 'llama' architecture is supported")
    L = k -> md["llama.$k"]
    cfg = LLaMACfg(
        Int(L("block_count")),
        Int(L("embedding_length")),
        Int(L("attention.head_count")),
        Int(L("attention.head_count_kv")),
        Int(L("attention.key_length")),
        Int(L("feed_forward_length")),
        Int(L("vocab_size")),
        Float32(L("attention.layer_norm_rms_epsilon")),
        Float32(get(md, "llama.rope.freq_base", 10000.0)),
        Int(get(md, "llama.rope.dimension_count", L("attention.key_length"))),
    )

    w = Dict{String,AbstractWeight}()
    for (name, t) in g.tensors
        name == "rope_freqs.weight" && continue   # precomputed table; we compute RoPE ourselves
        w[name] = _make_weight(g, t)
    end
    @assert haskey(w, "token_embd.weight") "missing token_embd.weight"

    embd = dequantize(w["token_embd.weight"])
    outd = haskey(w, "output.weight") ? dequantize(w["output.weight"]) : embd  # tied embeddings

    cos, sin = _rope_tables(cfg, max_seq)
    LLaMAModel(cfg, w, embd, outd, cos, sin, max_seq)
end

function _make_weight(g::GGUFFile, t::GGUFTensor)
    bytes = GGUF.tensor_view(g, t)
    if t.dtype == GGUF.GGML_F32
        if length(t.dims) == 1
            return F32Weight(collect(reinterpret(Float32, bytes)))
        else
            rows, cols = Int(t.dims[1]), Int(t.dims[2])
            # file stores (cols, rows) row-major -> transpose into (rows, cols)
            return F32Weight(Matrix{Float32}(reshape(reinterpret(Float32, bytes), (cols, rows))'))
        end
    else
        @assert length(t.dims) == 2 "only 2-D quantized tensors supported"
        return QuantWeight(bytes, t.dtype, Int(t.dims[1]), Int(t.dims[2]))
    end
end

function _rope_tables(cfg::LLaMACfg, max_seq::Int)
    d    = cfg.rope_dim
    half = d ÷ 2
    inv_freq = [Float32(cfg.rope_base) ^ Float32(-2i / d) for i in 0:half-1]
    freqs = [Float32(p) * inv_freq[i] for p in 0:max_seq-1, i in 1:half]  # (max_seq, half)
    return cos.(freqs)', sin.(freqs)'
end

# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------

# y = x / sqrt(mean(x^2) + eps) * weight        (x: n x T)
function rmsnorm(x::Matrix{Float32}, wgt::AbstractWeight, eps::Float32)
    wv = dequantize(wgt)
    @assert wv isa Vector
    y = similar(x)
    @inbounds for t in 1:size(x, 2)
        col = @view x[:, t]
        r = sqrt(dot(col, col) / Float32(length(col)) + eps)
        y[:, t] = wv .* (col ./ r)
    end
    y
end

# rotate each 2-D pair of dims by an angle that depends on the position
function _rope_heads!(A::Matrix{Float32}, n_head::Int, m::LLaMAModel, pos0::Int, T::Int)
    hd   = m.cfg.head_dim
    half = m.cfg.rope_dim ÷ 2
    c = @view m.rope_cos[:, pos0+1 : pos0+T]
    s = @view m.rope_sin[:, pos0+1 : pos0+T]
    @inbounds for h in 1:n_head
        base = (h - 1) * hd
        for t in 1:T
            for i in 1:half
                a = A[base + 2i - 1, t]
                b = A[base + 2i,     t]
                ci, si = c[i, t], s[i, t]
                A[base + 2i - 1, t] = a*ci - b*si
                A[base + 2i,     t] = a*si + b*ci
            end
        end
    end
end

function softmax_rows!(S::Matrix{Float32})
    @inbounds for t in 1:size(S, 1)
        row = @view S[t, :]
        mx = maximum(row)
        e = exp.(row .- mx)
        row .= e ./ sum(e)
    end
    S
end

# ---------------------------------------------------------------------------
# attention (GQA + causal mask + KV cache)
# ---------------------------------------------------------------------------

function attention(m::LLaMAModel, cache::KVCache, l::Int, x::Matrix{Float32})
    cfg = m.cfg
    T   = size(x, 2)
    hd  = cfg.head_dim
    pos0 = cache.pos

    h = rmsnorm(x, m.w["blk.$l.attn_norm.weight"], cfg.rms_eps)
    q = mm(m.w["blk.$l.attn_q.weight"], h)          # (n_head*hd, T)
    k = mm(m.w["blk.$l.attn_k.weight"], h)          # (n_kv*hd,   T)
    v = mm(m.w["blk.$l.attn_v.weight"], h)

    _rope_heads!(q, cfg.n_head,  m, pos0, T)
    _rope_heads!(k, cfg.n_kv_head, m, pos0, T)

    li = l + 1                                       # cache vectors are 1-based
    @. cache.k[li][:, pos0+1 : pos0+T] = k
    @. cache.v[li][:, pos0+1 : pos0+T] = v

    L = pos0 + T
    K = @view cache.k[li][:, 1:L]
    V = @view cache.v[li][:, 1:L]
    scale = Float32(1) / sqrt(Float32(hd))
    group = cfg.n_head ÷ cfg.n_kv_head

    out = Matrix{Float32}(undef, cfg.n_embd, T)
    for kvh in 1:cfg.n_kv_head
        Kb = @view K[(kvh-1)*hd+1 : kvh*hd, :]
        Vb = @view V[(kvh-1)*hd+1 : kvh*hd, :]
        for g in 0:group-1
            hh = (kvh - 1) * group + g + 1
            Qb = @view q[(hh-1)*hd+1 : hh*hd, :]
            S = (Qb' * Kb) * scale                    # (T, L)
            for t in 1:T                              # causal mask
                @inbounds @views S[t, pos0+t+1 : L] .= -Inf
            end
            softmax_rows!(S)
            out[(hh-1)*hd+1 : hh*hd, :] = Vb * S'   # (hd, L) * (L, T) = (hd, T)
        end
    end
    mm(m.w["blk.$l.attn_output.weight"], out)
end

# ---------------------------------------------------------------------------
# MLP (SwiGLU)
# ---------------------------------------------------------------------------

function mlp(m::LLaMAModel, l::Int, x::Matrix{Float32})
    h    = rmsnorm(x, m.w["blk.$l.ffn_norm.weight"], m.cfg.rms_eps)
    gate = mm(m.w["blk.$l.ffn_gate.weight"], h)
    up   = mm(m.w["blk.$l.ffn_up.weight"],   h)
    @. gate = gate / (1 + exp(-gate))     # silu
    gate .*= up
    mm(m.w["blk.$l.ffn_down.weight"], gate)
end

# ---------------------------------------------------------------------------
# full forward pass over NEW tokens only (history lives in the KV cache)
# returns logits: (vocab, T)
# ---------------------------------------------------------------------------

function forward(m::LLaMAModel, new_tokens::Vector{Int32}, cache::KVCache)
    T = length(new_tokens)
    @assert T > 0
    @assert cache.pos + T <= m.max_seq "context overflow (pos=$(cache.pos), +$T, max=$(m.max_seq))"

    # token ids are 0-based; Julia rows are 1-based -> +1
    x = Matrix{Float32}(m.embd[new_tokens .+ 1, :]')   # (n_embd, T); embd is (vocab, n_embd)
    for l in 0:m.cfg.n_layers-1            # tensor names are 0-indexed (blk.0 ... blk.N-1)
        x = x + attention(m, cache, l, x)
        x = x + mlp(m, l, x)
    end
    x = rmsnorm(x, m.w["output_norm.weight"], m.cfg.rms_eps)

    cache.pos += T
    m.outd * x                             # (vocab, T); outd is (vocab, n_embd)
end

end # module
