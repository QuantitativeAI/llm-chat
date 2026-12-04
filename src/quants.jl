module Quants

using Base.Threads
using LinearAlgebra

export AbstractWeight, F32Weight, QuantWeight, dequantize, gemv, mm

function threads_for(f, n::Int)
    if n < 512  # task-spawn overhead dominates for small tensors
        for i in 1:n
            f(i)
        end
        return nothing
    end
    nt = Threads.nthreads()
    chunk = cld(n, nt)
    @sync for t in 1:nt
        Threads.@spawn for i in ((t-1)*chunk+1):min(t*chunk, n)
            f(i)
        end
    end
    nothing
end

const F16LUT = Float32[Float32(reinterpret(Float16, UInt16(i))) for i in 0:65535]
# GGUF uses little-endian byte order (first byte is low, second is high)
# For bytes [lo, hi], the value is hi << 8 | lo
f16_to_f32(lo::UInt8, hi::UInt8) = F16LUT[(Int(hi) << 8 | Int(lo)) + 1]

abstract type AbstractWeight end

struct F32Weight <: AbstractWeight
    A::AbstractArray{Float32}
end

mutable struct QuantWeight <: AbstractWeight
    bytes::AbstractVector{UInt8}
    dtype::UInt32
    rows::Int
    cols::Int
    cached::Matrix{Float32}  # dequantized weight stored TRANSPOSED (cols, rows)
                             # so the dequant kernels write contiguously
    filled::Bool
    function QuantWeight(bytes, dtype, rows, cols)
        new(bytes, dtype, rows, cols, Matrix{Float32}(undef, cols, rows), false)
    end
end

dequantize(w::F32Weight) = w.A

function dequantize(w::QuantWeight)
    # logical (rows, cols) matrix; lazily fills the cache if needed
    w.filled || dequantize!(w)
    collect(transpose(w.cached))
end

function dequantize!(w::QuantWeight)
    if w.dtype == 0x08
        _dequant_q8_0!(w)
    elseif w.dtype == 0x02
        _dequant_q4_0!(w)
    else
        error("unsupported quant dtype $(w.dtype)")
    end
    w.filled = true
    return w.cached  # storage, transposed: (cols, rows)
end

function _dequant_q8_0!(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = w.cached  # (cols, rows): writes to W[j*32+i, r] are contiguous
    threads_for(rows) do r
        base = (r - 1) * nb * 34
        @inbounds @simd for j in 0:nb-1
            d   = f16_to_f32(b[base + j*34 + 1], b[base + j*34 + 2])
            off = base + j*34 + 2
            @simd for i in 1:32
                W[j*32 + i, r] = d * Float32(reinterpret(Int8, b[off + i]))
            end
        end
    end
end

function _dequant_q4_0!(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = w.cached  # (cols, rows): writes to W[j*32+..., r] are contiguous
    threads_for(rows) do r
        base = (r - 1) * nb * 18
        @inbounds @simd for j in 0:nb-1
            d = f16_to_f32(b[base + j*18 + 1], b[base + j*18 + 2])
            @simd for i in 0:15
                qbyte = b[base + j*18 + 2 + 1 + i]
                W[j*32 + 2i + 1, r] = d * (Float32(qbyte & 0x0f) - 8)
                W[j*32 + 2i + 2, r] = d * (Float32(qbyte >>> 4)  - 8)
            end
        end
    end
    W
end

function gemv(w::QuantWeight, x::AbstractVector{Float32})
    y = Vector{Float32}(undef, w.rows)
    if w.dtype == 0x08
        _gemv_q8_0!(y, w, x)              # fused dequant-GEMV: decode hot path
    else
        w.filled || dequantize!(w)
        mul!(y, transpose(w.cached), x)      # BLAS gemv on transposed storage: -> y(rows)
    end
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

function mm(w::AbstractWeight, X::Matrix{Float32})
    if size(X, 2) == 1
        y = mm(w, X[:, 1])
        return reshape(y, (length(y), 1))
    end
    if w isa QuantWeight
        w.filled || dequantize!(w)
        # storage is transposed (cols, rows); BLAS takes the transposed A
        # operand for free via an op flag
        return transpose(w.cached) * X
    end
    w.A * X
end

function mm(w::AbstractWeight, x::AbstractVector{Float32})
    if w isa QuantWeight
        return gemv(w, x)
    end
    w.A * x
end

end # module
