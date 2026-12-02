# Minimal LLaMA / Qwen2 inference driver — no external dependencies.
#
#   julia run_single_prompt.jl [max_tokens]
#
# Optional CLI overrides:
#   julia run_single_prompt.jl --config config.qwen2-7b.toml
#   julia run_single_prompt.jl --path /path/to/model.gguf --max-tokens 512
#   julia run_single_prompt.jl --temperature 0.5 --top-k 30
#
using Printf

if !@isdefined(LLM)
    include("src/LLM.jl")
    using .LLM
    using .LLM.Tokenizer: chat_prompt_template
    using .LLM.Config: load_config, apply_overrides
end

function parse_args(ARGS::Vector{String})
    cfg_path   = nothing
    overrides  = Dict{Symbol,Any}()
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if a == "--config" && i + 1 <= length(ARGS)
            cfg_path = ARGS[i + 1]; i += 2
        elseif a == "--path" && i + 1 <= length(ARGS)
            overrides[:path] = ARGS[i + 1]; i += 2
        elseif a == "--max-tokens" && i + 1 <= length(ARGS)
            overrides[:max_tokens] = parse(Int, ARGS[i + 1]); i += 2
        elseif a == "--max-seq" && i + 1 <= length(ARGS)
            overrides[:max_seq] = parse(Int, ARGS[i + 1]); i += 2
        elseif a == "--temperature" && i + 1 <= length(ARGS)
            overrides[:temperature] = parse(Float32, ARGS[i + 1]); i += 2
        elseif a == "--top-k" && i + 1 <= length(ARGS)
            overrides[:top_k] = parse(Int, ARGS[i + 1]); i += 2
        elseif a == "--top-p" && i + 1 <= length(ARGS)
            overrides[:top_p] = parse(Float32, ARGS[i + 1]); i += 2
        elseif a == "--chat-template" && i + 1 <= length(ARGS)
            overrides[:chat_template] = Symbol(ARGS[i + 1]); i += 2
        else
            overrides[:max_tokens] = parse(Int, a); i += 1
        end
    end
    return cfg_path, overrides
end

function main()
    cfg_path, overrides = parse_args(ARGS)
    cfg = apply_overrides(load_config(cfg_path === nothing ? "config.toml" : cfg_path), overrides)
    max_tokens = get(overrides, :max_tokens, cfg.max_tokens)
    model_path = get(overrides, :path, cfg.path)

    println("== loading GGUF: $model_path ==")
    g = read_gguf(model_path)
    max_cache = cfg.max_seq + max_tokens + 100  # extra space for decode
    model = load_model(g; max_seq = max_cache)
    tok = BPETokenizer(g)
    cache = KVCache(model.cfg, max_cache)
    buf = ForwardBuf(model.cfg, max_cache)  # pre-allocated buffers

    md = g.metadata
    bos_raw = get(md, "tokenizer.ggml.bos_token_id", get(md, "tokenizer.bos_token_id", 151643))
    eos_raw = get(md, "tokenizer.ggml.eos_token_id", get(md, "tokenizer.eos_token_id", 151645))
    bos = Int32(bos_raw)
    eos = Int32(eos_raw)

    template = get(overrides, :chat_template, cfg.chat_template)
    prompt = chat_prompt_template(template, [
        ("system", "You are a helpful, concise assistant."),
        ("user",  "Describe a solution to a differential equation."),
    ])
    ids = [bos]; append!(ids, tokenize(tok, prompt))
    @printf("prompt: %d tokens\n", length(ids))

    println("== prefill ==")
    logits = forward(model, ids, cache, buf)

    # Sample first token
    println("== decode ==")
    print("assistant: ")
    t_start = time()
    n = 0
    while n < max_tokens
        id = sample_token(logits[:, end]; temperature = cfg.temperature,
                          top_k     = cfg.top_k,
                          top_p     = cfg.top_p)
        push!(ids, id)
        n += 1
        id == eos && break
        print(detokenize(tok, [id]))
        flush(stdout)
        logits = forward(model, [id], cache, buf)
    end
    dt = time() - t_start
    println()
    @printf("\n%d tokens in %.2fs -> %.1f tok/s (ctx=%d)\n", n, dt, n / dt, cache.pos)
end

main()
