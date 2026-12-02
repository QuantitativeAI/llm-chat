module Quants

using Base.Threads
using LinearAlgebra

export AbstractWeight, F32Weight, QuantWeight, dequantize, gemv, mm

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

const F16LUT = Float32[Float32(reinterpret(Float16, UInt16(i))) for i in 0:65535]
# GGUF uses little-endian byte order (first byte is low, second is high)
# For bytes [lo, hi], the value is hi << 8 | lo
f16_to_f32(lo::UInt8, hi::UInt8) = F16LUT[(Int(hi) << 8 | Int(lo)) + 1]

abstract type AbstractWeight end

struct F32Weight <: AbstractWeight
    A::AbstractArray{Float32}
end

struct QuantWeight <: AbstractWeight
    bytes::AbstractVector{UInt8}
    dtype::UInt32
    rows::Int
    cols::Int
    cached::Matrix{Float32}  # cached dequantized weight
    function QuantWeight(bytes, dtype, rows, cols)
        new(bytes, dtype, rows, cols, zeros(Float32, rows, cols))
    end
end

dequantize(w::F32Weight) = w.A

function dequantize(w::QuantWeight)
    # Return cached dequantized weight (caller must ensure it's been filled)
    w.cached
end

function dequantize!(w::QuantWeight)
    if w.dtype == 0x08
        _dequant_q8_0!(w)
    elseif w.dtype == 0x02
        _dequant_q4_0!(w)
    else
        error("unsupported quant dtype $(w.dtype)")
    end
    return w.cached
end

function _dequant_q8_0!(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = w.cached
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
end

function _dequant_q4_0!(w::QuantWeight)
    rows, cols = w.rows, w.cols
    @assert cols % 32 == 0
    b = w.bytes
    nb = cols ÷ 32
    W = w.cached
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

function mm(w::AbstractWeight, X::Matrix{Float32})
    if size(X, 2) == 1
        y = mm(w, X[:, 1])
        return reshape(y, (length(y), 1))
    end
    # Prefill: use cached dequantized weight
    if w isa QuantWeight
        A = dequantize(w)
    else
        A = w.A
    end
    A * X
end

function mm(w::AbstractWeight, x::AbstractVector{Float32})
    if w isa QuantWeight
        return gemv(w, x)
    end
    w.A * x
end

end # module
