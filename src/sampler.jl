module Sampler

export sample_token

# temperature scaling -> optional top-k -> optional top-p -> softmax -> sample
function sample_token(logits::Vector{Float32};
                      temperature::Float32 = 0.8f0,
                      top_k::Int = 0,
                      top_p::Float32 = 1.0f0)
    z = logits ./ temperature
    z .-= maximum(z)                        # numerical stability

    if top_k > 0
        # the top_k-th largest value = the (n-top_k+1)-th smallest
        thr = partialsort(z, length(z) - top_k + 1)
        z[z .< thr] .= -Inf
    end

    if top_p < 1.0f0
        e   = exp.(z)
        tot = sum(e)
        idx = sortperm(e, rev = true)
        csum, cut = zero(Float32), length(idx)
        for (i, j) in enumerate(idx)
            csum += e[j]
            if csum >= top_p * tot
                cut = i
                break
            end
        end
        for j in idx[cut+1:end]
            z[j] = -Inf
        end
    end

    e = exp.(z)
    p = e ./ sum(e)
    r = rand(Float32)
    csum = zero(Float32)
    for (i, pi) in enumerate(p)
        csum += pi
        r <= csum && return Int32(i - 1)    # row i (1-based) -> token id i-1 (0-based)
    end
    Int32(length(p) - 1)                    # rounding fallback
end

end # module
