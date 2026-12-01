# Minimal LLaMA inference driver — no external dependencies.
#
#   julia run.jl [max_tokens]
#
using Printf

# Only include and load the module if it isn't already defined in Main
if !@isdefined(LLM)
    include("src/LLM.jl")
    using .LLM
end

const MODEL_PATH = "/mnt/models/llama/Llama-3.2-1B-Instruct-Q8_0.gguf"

function main()
    max_tokens = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 256
    prompt = chat_prompt([
        ("system", "You are a helpful, concise assistant."),
        ("user",  "What is the capital of France?"), #"In two sentences, explain how a transformer language model predicts the next token."
    ])
    
    cnt = 0
    println("== loading GGUF ==")
    @time g = read_gguf(MODEL_PATH)
    @time model = load_model(g; max_seq = 2048)
    @time tok = BPETokenizer(g)
    cache = KVCache(model.cfg, 2048)
    bos = Int32(g.metadata["tokenizer.ggml.bos_token_id"])
    eos = Int32(g.metadata["tokenizer.ggml.eos_token_id"])

    while !isempty(prompt)
	    ids = [bos]; append!(ids, tokenize(tok, prompt))
	    @printf("prompt: %d tokens\n", length(ids))

	    println("== prefill ==")
	    @time logits = forward(model, ids, cache)

	    println("== decode ==")
	    print("assistant: ")
	    t_start = time()
	    n = 0
	    while n < max_tokens
		id = sample_token(logits[:, end]; temperature = 0.3f0, top_k = 70, top_p = 0.9f0)
		push!(ids, id)
		n += 1
		id == eos && break
		print(detokenize(tok, [id]))   # vector form decodes "Ġ"->space etc.
		flush(stdout)
		logits = forward(model, [id], cache)
	    end
	    dt = time() - t_start
	    println()
	    @printf("\n%d tokens in %.2fs -> %.1f tok/s (ctx=%d)\n", n, dt, n / dt, cache.pos)
	    prompt = chat_prompt([
		("system", "You are a helpful, concise assistant."),
		("user",  "Describe is a solution to a differential equation."), #"In two sentences, explain how a transformer language model predicts the next token."
	    ])
	    cnt += 1
	    if cnt > 1
	    	break
	    end
    end
end

main()
