# Golden/regression tests for quants.jl and tokenizer.jl.
# Deterministic output: run before and after the optimization edits and diff.
include(joinpath(@__DIR__, "..", "src", "LLM.jl"))
using .LLM
using .LLM.Quants
using .LLM.Quants: dequantize!
using .LLM.Tokenizer
using .LLM.GGUF
using Random

# ---- independent native reference (uses Base Float16, not the module LUT) ----
f16le(lo, hi) = Float32(reinterpret(Float16, UInt16(lo) | (UInt16(hi) << 8)))

function ref_dequant(bytes, dtype, rows, cols)
    A = Matrix{Float32}(undef, rows, cols)
    stride = dtype == 0x08 ? 34 : 18
    nb = cols ÷ 32
    for r in 1:rows
        for j in 0:nb-1
            base = (r - 1) * nb * stride + j * stride
            d = f16le(bytes[base + 1], bytes[base + 2])
            if dtype == 0x08
                for i in 1:32
                    A[r, j*32 + i] = d * Float32(reinterpret(Int8, bytes[base + 2 + i]))
                end
            else
                for i in 0:15
                    qb = bytes[base + 3 + i]
                    A[r, j*32 + 2i + 1] = d * (Float32(qb & 0x0f) - 8)
                    A[r, j*32 + 2i + 2] = d * (Float32(qb >> 4) - 8)
                end
            end
        end
    end
    A
end

rng = MersenneTwister(42)

function synth(dtype)
    rows, cols = 4, 64
    stride = dtype == 0x08 ? 34 : 18
    nb = cols ÷ 32
    b = rand(rng, UInt8, rows * nb * stride)
    for r in 1:rows, j in 0:nb-1   # sane scales: f16 1.0
        base = (r - 1) * nb * stride + j * stride
        b[base + 1] = 0x00; b[base + 2] = 0x3c
    end
    QuantWeight(b, dtype, rows, cols)
end

println("== quants ==")
for (name, dtype) in (("q8", 0x08), ("q4", 0x02))
    w = synth(dtype)
    Aref = ref_dequant(w.bytes, dtype, w.rows, w.cols)
    dequantize!(w)
    A = dequantize(w)
    println(name, "_dequant: ", repr(A))
    println(name, "_dequant_vs_ref: ", maximum(abs.(A .- Aref)) < 1e-6 ? "PASS" : "FAIL ($(maximum(abs.(A .- Aref))))")
    x = randn(rng, Float32, w.cols)
    y = gemv(w, x)
    yref = Aref * x
    err = maximum(abs.(y .- yref))
    println(name, "_gemv: ", repr(y))
    println(name, "_gemv_vs_ref_maxerr: ", err < 5e-3 ? "PASS" : "FAIL($err)")
end

# ---- tokenizer goldens (real Llama GGUF) ----
println("== tokenizer ==")
g = read_gguf("/mnt/models/llama/Llama-3.2-1B-Instruct-Q8_0.gguf")
tok = BPETokenizer(g)

btu = Tokenizer.bytes_to_unicode()
println("bytes_to_unicode: ", repr(sort(collect(pairs(btu)))))

tests = [
    "Hello, world!",
    "Unicode — café émojis 🎉 test",
    "Quote \"test\" 'single' (parens) 12345",
    "new\nline\ttab  spaces   digit 42",
    "The quick brown fox jumps over the lazy dog.",
    "LLaMA 7B cost: \$5,000 (2024) — see §3.1",
]
for s in tests
    ids = tokenize(tok, s)
    println("tok: ", repr(s), " -> ", repr(ids))
    println("   roundtrip: ", detokenize(tok, ids) == s)
end

msgs = [("system", "SYS TEXT"), ("user", "USER TEXT")]
println("chat_llama: ", repr(chat_prompt(msgs)))
println("chat_qwen2: ", repr(chat_prompt_qwen2(msgs)))  # expected to change ($role fix)
