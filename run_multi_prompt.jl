# Minimal LLaMA / Qwen2 inference driver (multi-prompt)
#
#   julia run_multi_prompt.jl [max_tokens]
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
    @time g = read_gguf(model_path)
    @time model = load_model(g; max_seq = cfg.max_seq)
    @time tok = BPETokenizer(g)
    cache = KVCache(model.cfg, cfg.max_seq)
    buf = ForwardBuf(model.cfg, cfg.max_seq)

    md = g.metadata
    bos_raw = get(md, "tokenizer.ggml.bos_token_id", get(md, "tokenizer.bos_token_id", 151643))
    eos_raw = get(md, "tokenizer.ggml.eos_token_id", get(md, "tokenizer.eos_token_id", 151645))
    bos = Int32(bos_raw)
    eos = Int32(eos_raw)

    template = get(overrides, :chat_template, cfg.chat_template)

    prompts = [
        [("system", "You are a helpful, concise assistant."),
         ("user",   "What is the capital of France?")],
        [("system", "You are a helpful, concise assistant."),
         ("user",   "Describe a solution to a differential equation.")],
    ]

    for (pi, messages) in enumerate(prompts)
        prompt = chat_prompt_template(template, messages)
        ids = [bos]; append!(ids, tokenize(tok, prompt))
        @printf("== prompt %d: %d tokens ==\n", pi, length(ids))

        println("== prefill ==")
        @time logits = forward(model, ids, cache, buf)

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
            @time logits = forward(model, [id], cache, buf)
        end
        dt = time() - t_start
        println()
        @printf("\n%d tokens in %.2fs -> %.1f tok/s (ctx=%d)\n", n, dt, n / dt, cache.pos)
    end
end

main()
