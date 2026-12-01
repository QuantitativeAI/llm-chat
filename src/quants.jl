module Quants

using Base.Threads
using LinearAlgebra

export AbstractWeight, F32Weight, QuantWeight, dequantize, gemv, mm

# run f(i) for i in 1:n across the thread pool (static chunking)
# (f first: `threads_for(n) do i ... end` puts the do-block first)
function threads_for(f, n::Int)
    nt = Threads.nthreads()
    chunk = cld(n, nt)
    @sync for t in 1:nt
        Threads.@spawn for i in ((t-1)*chunk+1):min(t*chunk, n)
            f(i)
        end
    end
    nothing
end

# ---------------------------------------------------------------------------
# Float16 -> Float32 lookup table, indexed by the raw f16 bits (+1 for 1-based)
# ---------------------------------------------------------------------------
const F16LUT = Float32[Float32(reinterpret(Float16, UInt16(i))) for i in 0:65535]
f16_to_f32(lo::UInt8, hi::UInt8) = F16LUT[(Int(hi) << 8 | Int(lo)) + 1]

# ---------------------------------------------------------------------------
# weight containers
# ---------------------------------------------------------------------------
abstract type AbstractWeight end

# Plain Float32 data (matrix for 2-D tensors, vector for 1-D)
struct F32Weight <: AbstractWeight
    A::AbstractArray{Float32}
end

# Quantized data, kept as raw bytes (a view into the mmap — no copy)
struct QuantWeight <: AbstractWeight
    bytes::AbstractVector{UInt8}
    dtype::UInt32
    rows::Int
    cols::Int
end

# ---------------------------------------------------------------------------
# dequantize to Float32 (rows x cols, row-major logical layout)
# ---------------------------------------------------------------------------

dequantize(w::F32Weight) = w.A

function dequantize(w::QuantWeight)
    if     w.dtype == 0x08 return _dequant_q8_0(w)
    elseif w.dtype == 0x02 return _dequant_q4_0(w)
    else error("unsupported quant dtype $(w.dtype)")
    end
end

# Q8_0: block of 32 = [d: f16][qs: 32 x i8];  value = d * qs
function _dequant_q8_0(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = Matrix{Float32}(undef, rows, cols)
    threads_for(rows) do r
        base = (r - 1) * nb * 34
        @inbounds @simd for j in 0:nb-1
            d   = f16_to_f32(b[base + j*34 + 1], b[base + j*34 + 2])
            off = base + j*34 + 2
            @simd for i in 1:32
                W[r, j*32 + i] = d * Float32(reinterpret(Int8, b[off + i]))
            end
        end
    end
    W
end

# Q4_0: block of 32 = [d: f16][qs: 16 bytes, two 4-bit codes each]
#       value = d * (code - 8)
function _dequant_q4_0(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = Matrix{Float32}(undef, rows, cols)
    threads_for(rows) do r
        base = (r - 1) * nb * 18
        @inbounds @simd for j in 0:nb-1
            d = f16_to_f32(b[base + j*18 + 1], b[base + j*18 + 2])
            @simd for i in 0:15
                qbyte = b[base + j*18 + 2 + 1 + i]
                W[r, j*32 + 2i + 1] = d * (Float32(qbyte & 0x0f) - 8)
                W[r, j*32 + 2i + 2] = d * (Float32(qbyte >>> 4)  - 8)
            end
        end
    end
    W
end

# ---------------------------------------------------------------------------
# fused dequant-GEMV:  y = W * x   (W: rows x cols quantized, x: cols -> y: rows)
# memory-bandwidth bound; dequantize each block on the fly, no temp matrix
# ---------------------------------------------------------------------------

function gemv(w::QuantWeight, x::AbstractVector{Float32})
    y = Vector{Float32}(undef, w.rows)
    _gemv_q8_0!(y, w, x)
    y
end

function _gemv_q8_0!(y::Vector{Float32}, w::QuantWeight, x::AbstractVector{Float32})
    rows, cols = w.rows, w.cols
    b = w.bytes
    nb = cols ÷ 32
    threads_for(rows) do r
        base = (r - 1) * nb * 34
        s = zero(Float32)
        @inbounds for j in 0:nb-1
            d = f16_to_f32(b[base + j*34 + 1], b[base + j*34 + 2])
            off = base + j*34 + 2
            acc = zero(Float32)
            @simd for i in 1:32
                acc += Float32(reinterpret(Int8, b[off + i])) * x[j*32 + i]
            end
            s += d * acc
        end
        y[r] = s
    end
    y
end

# ---------------------------------------------------------------------------
# unified matmul entry point
#   mm(W, X::Matrix)  -> prefill: dequantize, then BLAS GEMM
#   mm(W, x::Vector)  -> decode:  fused dequant-GEMV (quant) or BLAS (f32)
# ---------------------------------------------------------------------------

function mm(w::AbstractWeight, X::Matrix{Float32})
    if size(X, 2) == 1
        # decode step: single column -> fused GEMV (no full dequantize)
        y = mm(w, X[:, 1])
        return reshape(y, (length(y), 1))
    end
    A = dequantize(w)
    @assert A isa Matrix "mm with a matrix expects a 2-D weight"
    A * X
end

function mm(w::AbstractWeight, x::AbstractVector{Float32})
    if w isa QuantWeight
        return gemv(w, x)
    end
    w.A * x
end

end # module
