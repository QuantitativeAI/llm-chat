module Model

using LinearAlgebra
using ..GGUF
import ..Quants: AbstractWeight, F32Weight, QuantWeight, dequantize, dequantize!, mm

export ModelConfig, Model, LayerSpec, KVCache, PRIMITIVES, NORMS,
       load_model, forward, ForwardBuf

struct LayerSpec
    kind::Symbol
    variant::Symbol
    params::Dict{Symbol,Any}
end

struct ModelConfig
    arch::String
    use_qknorm::Bool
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
    block::Vector{LayerSpec}
end

struct Model
    cfg::ModelConfig
    w::Dict{String,AbstractWeight}
    embd::Matrix{Float32}
    outd::Matrix{Float32}
    rope_cos::Matrix{Float32}
    rope_sin::Matrix{Float32}
    max_seq::Int
end

mutable struct KVCache
    k::Vector{Matrix{Float32}}
    v::Vector{Matrix{Float32}}
    pos::Int
    function KVCache(cfg::ModelConfig, max_seq::Int)
        d = cfg.n_kv_head * cfg.head_dim
        new([Matrix{Float32}(undef, d, max_seq) for _ in 1:cfg.n_layers],
            [Matrix{Float32}(undef, d, max_seq) for _ in 1:cfg.n_layers], 0)
    end
end

# Pre-allocated buffers to eliminate allocations during decode
mutable struct ForwardBuf
    x::Matrix{Float32}        # (n_embd, max_seq)
    h::Matrix{Float32}        # (n_embd, max_seq) for norm input
    q::Matrix{Float32}        # (n_head*head_dim, max_seq)
    k::Matrix{Float32}        # (n_kv_head*head_dim, max_seq)
    v::Matrix{Float32}        # (n_kv_head*head_dim, max_seq)
    gate::Matrix{Float32}     # (ffn_dim, max_seq)
    up::Matrix{Float32}       # (ffn_dim, max_seq)
    out::Matrix{Float32}      # (n_embd, max_seq) for attention output
    logit_buf::Vector{Float32} # (vocab,)
    function ForwardBuf(cfg::ModelConfig, max_seq::Int)
        new(
            Matrix{Float32}(undef, cfg.n_embd, max_seq),
            Matrix{Float32}(undef, cfg.n_embd, max_seq),
            Matrix{Float32}(undef, cfg.n_head * cfg.head_dim, max_seq),
            Matrix{Float32}(undef, cfg.n_kv_head * cfg.head_dim, max_seq),
            Matrix{Float32}(undef, cfg.n_kv_head * cfg.head_dim, max_seq),
            Matrix{Float32}(undef, cfg.ffn_dim, max_seq),
            Matrix{Float32}(undef, cfg.ffn_dim, max_seq),
            Matrix{Float32}(undef, cfg.n_embd, max_seq),
            Vector{Float32}(undef, cfg.vocab_size),
        )
    end
end

function _md_get(md::Dict{String,Any}, arch::String, candidates::Vector{String}, default_val)
    prefix = "$arch."
    for c in candidates
        k = prefix * c
        if haskey(md, k)
            return md[k]
        end
    end
    for c in candidates
        if haskey(md, c)
            return md[c]
        end
    end
    return default_val
end

function load_model(g::GGUFFile; max_seq = 2048)
    md   = g.metadata
    arch = get(md, "general.architecture", nothing)
    arch in ("llama", "qwen2") || error("unsupported architecture: $arch")

    n_layers    = Int(_md_get(md, arch, ["block_count", "num_hidden_layers"],          28))
    n_embd      = Int(_md_get(md, arch, ["embedding_length", "hidden_size"],            2048))
    n_head      = Int(_md_get(md, arch, ["attention.head_count", "num_attention_heads"], 16))
    n_kv_head   = Int(_md_get(md, arch, ["attention.head_count_kv", "num_key_value_heads"], n_head))
    head_dim_raw = _md_get(md, arch, ["attention.key_length", "attention.head_length", "num_attention_heads"], n_embd ÷ n_head)
    head_dim    = head_dim_raw isa Integer ? head_dim_raw : Int(head_dim_raw)
    ffn_dim     = Int(_md_get(md, arch, ["feed_forward_length", "intermediate_size"],    8192))
    vocab_size_raw = _md_get(md, arch, ["vocab_size"], 151936)
    vocab_size = Int(vocab_size_raw)
    rms_eps     = Float32(_md_get(md, arch, ["attention.layer_norm_rms_epsilon", "rms_norm_eps"], 1e-6))
    rope_base   = Float32(_md_get(md, arch, ["rope.freq_base", "rope_theta"],           10000.0))
    rope_dim    = Int(_md_get(md, arch, ["rope.dimension_count", "rotary_dim"],          head_dim))
    qknorm      = Bool(_md_get(md, arch, ["attention.use_qknorm", "qk_norm"],           false))

    cfg = ModelConfig(
        arch, qknorm, n_layers, n_embd, n_head, n_kv_head, head_dim, ffn_dim,
        vocab_size, rms_eps, rope_base, rope_dim, _default_block(qknorm),
    )

    w = Dict{String,AbstractWeight}()
    for (name, t) in g.tensors
        name == "rope_freqs.weight" && continue
        w[name] = _make_weight(g, t)
    end
    embd_key = haskey(w, "token_embd.weight") ? "token_embd.weight" : "tok_embeddings.weight"
    @assert haskey(w, embd_key) "missing embedding weight (tried $embd_key)"

    embd = dequantize(w[embd_key])
    out_key = haskey(w, "output.weight") ? "output.weight" : haskey(w, "lm_head.weight") ? "lm_head.weight" : nothing
    outd = out_key !== nothing ? dequantize(w[out_key]) : embd

    cos, sin = _rope_tables(cfg, max_seq * 2)  # extra space for decode
    Model(cfg, w, embd, outd, cos, sin, max_seq)
end

function _default_block(qknorm::Bool)
    [
        LayerSpec(:attn, :gqa,    Dict{Symbol,Any}(:norm => :rms, :norm_name => :attn_norm, :qknorm => qknorm)),
        LayerSpec(:mlp,  :swiglu, Dict{Symbol,Any}(:norm => :rms, :norm_name => :ffn_norm)),
    ]
end

function _make_weight(g::GGUFFile, t::GGUFTensor)
    bytes = GGUF.tensor_view(g, t)
    if t.dtype == GGUF.GGML_F32
        if length(t.dims) == 1
            return F32Weight(collect(reinterpret(Float32, bytes)))
        else
            rows, cols = Int(t.dims[1]), Int(t.dims[2])
            return F32Weight(Matrix{Float32}(reshape(reinterpret(Float32, bytes), (cols, rows))'))
        end
    else
        @assert length(t.dims) == 2 "only 2-D quantized tensors supported"
        w = QuantWeight(bytes, t.dtype, Int(t.dims[1]), Int(t.dims[2]))
        dequantize!(w)  # Fill the cache immediately
        return w
    end
end

function _rope_tables(cfg::ModelConfig, max_seq::Int)
    d    = cfg.rope_dim
    half = d ÷ 2
    inv_freq = [Float32(cfg.rope_base) ^ Float32(-2i / d) for i in 0:half-1]
    freqs = [Float32(p) * inv_freq[i] for p in 0:2*max_seq-1, i in 1:half]
    return cos.(freqs)', sin.(freqs)'
end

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

function rmsnorm_heads!(A::Matrix{Float32}, n_head::Int, wgt::AbstractWeight, eps::Float32)
    hd = size(A, 1) ÷ n_head
    wv = dequantize(wgt)
    @assert wv isa Vector && length(wv) == hd "qk-norm weight must be (head_dim,)"
    @inbounds for h in 1:n_head
        base = (h - 1) * hd
        for t in 1:size(A, 2)
            col = @view A[base+1 : base+hd, t]
            r = sqrt(dot(col, col) / Float32(hd) + eps)
            A[base+1 : base+hd, t] = wv .* (col ./ r)
        end
    end
    A
end

const NORMS = Dict{Symbol,Function}(
    :rms => rmsnorm,
)

function _apply_norm(m::Model, l::Int, x::Matrix{Float32}, norm::Symbol, name::Symbol)
    NORMS[norm](x, m.w["blk.$l.$(name).weight"], m.cfg.rms_eps)
end

function _rope_heads!(A::Matrix{Float32}, n_head::Int, m::Model, pos0::Int, T::Int)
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

function attention(m::Model, cache::KVCache, l::Int, h::Matrix{Float32}; qknorm::Bool = false)
    cfg = m.cfg
    T   = size(h, 2)
    hd  = cfg.head_dim
    pos0 = cache.pos
    @assert pos0 + T <= size(cache.k[1], 2) "cache overflow: pos0=$pos0, T=$T, cache_size=$(size(cache.k[1], 2))"

    q = mm(m.w["blk.$l.attn_q.weight"], h)
    k = mm(m.w["blk.$l.attn_k.weight"], h)
    v = mm(m.w["blk.$l.attn_v.weight"], h)
    if haskey(m.w, "blk.$l.attn_q.bias")
        q .+= dequantize(m.w["blk.$l.attn_q.bias"])
    end
    if haskey(m.w, "blk.$l.attn_k.bias")
        k .+= dequantize(m.w["blk.$l.attn_k.bias"])
    end
    if haskey(m.w, "blk.$l.attn_v.bias")
        v .+= dequantize(m.w["blk.$l.attn_v.bias"])
    end

    if qknorm
        q = rmsnorm_heads!(q, cfg.n_head,   m.w["blk.$l.attn_q_norm.weight"], cfg.rms_eps)
        k = rmsnorm_heads!(k, cfg.n_kv_head, m.w["blk.$l.attn_k_norm.weight"], cfg.rms_eps)
    end

    _rope_heads!(q, cfg.n_head,  m, pos0, T)
    _rope_heads!(k, cfg.n_kv_head, m, pos0, T)

    li = l + 1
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
            S = (Qb' * Kb) * scale
            for t in 1:T
                @inbounds @views S[t, pos0+t+1 : L] .= -Inf
            end
            softmax_rows!(S)
            out[(hh-1)*hd+1 : hh*hd, :] = Vb * S'
        end
    end
    mm(m.w["blk.$l.attn_output.weight"], out)
end

function mlp(m::Model, l::Int, h::Matrix{Float32})
    gate = mm(m.w["blk.$l.ffn_gate.weight"], h)
    up   = mm(m.w["blk.$l.ffn_up.weight"],   h)
    @. gate = gate / (1 + exp(-gate))
    gate .*= up
    mm(m.w["blk.$l.ffn_down.weight"], gate)
end

function prim_attn(m::Model, cache::KVCache, l::Int, x::Matrix{Float32};
                   norm::Symbol = :rms, norm_name::Symbol = :attn_norm, qknorm::Bool = false)
    attention(m, cache, l, _apply_norm(m, l, x, norm, norm_name); qknorm = qknorm)
end

function prim_mlp(m::Model, cache::KVCache, l::Int, x::Matrix{Float32};
                  norm::Symbol = :rms, norm_name::Symbol = :ffn_norm)
    mlp(m, l, _apply_norm(m, l, x, norm, norm_name))
end

const PRIMITIVES = Dict{Tuple{Symbol,Symbol},Function}(
    (:attn, :gqa)    => prim_attn,
    (:attn, :mha)    => prim_attn,
    (:mlp,  :swiglu) => prim_mlp,
)

# Optimized forward with pre-allocated buffers
function forward(m::Model, new_tokens::Vector{Int32}, cache::KVCache, buf::ForwardBuf)
    T = length(new_tokens)
    @assert T > 0
    @assert cache.pos + T <= size(cache.k[1], 2) "cache overflow: pos=$(cache.pos), T=$T, max=$(size(cache.k[1], 2))"

    # Load embeddings into buffer (only use first T columns)
    @inbounds for i in 1:T
        buf.x[:, i] .= m.embd[new_tokens[i] + 1, :]
    end

    x = copy(@view buf.x[:, 1:T])  # copy to avoid view issues
    for l in 0:m.cfg.n_layers-1
        for ls in m.cfg.block
            if ls.kind == :attn
                h = _apply_norm(m, l, x, ls.params[:norm], ls.params[:norm_name])
                attn_delta = attention(m, cache, l, h; qknorm = ls.params[:qknorm])
                @assert size(x) == size(attn_delta) "Layer $l attn: x=$(size(x)) delta=$(size(attn_delta))"
                @inbounds x .+= attn_delta
            elseif ls.kind == :mlp
                h = _apply_norm(m, l, x, ls.params[:norm], ls.params[:norm_name])
                mlp_delta = mlp(m, l, h)
                @assert size(x) == size(mlp_delta) "Layer $l mlp: x=$(size(x)) delta=$(size(mlp_delta))"
                @inbounds x .+= mlp_delta
            end
        end
    end

    # Final norm
    x = rmsnorm(x, m.w["output_norm.weight"], m.cfg.rms_eps)
    cache.pos += T

    # Compute logits from last token
    return vec(m.outd * x[:, end])
end

# Legacy forward (allocates)
function forward(m::Model, new_tokens::Vector{Int32}, cache::KVCache)
    buf = ForwardBuf(m.cfg, m.max_seq)
    forward(m, new_tokens, cache, buf)
end

end # module
