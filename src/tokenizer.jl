module Tokenizer

using ..GGUF

export BPETokenizer, tokenize, detokenize, chat_prompt, chat_prompt_qwen2

# LLaMA pre-tokenization pattern (llama.cpp "llama-bpe")
# NOTE: must stay on ONE line — whitespace inside a triple-quoted regex
# literal becomes part of the pattern.
const LLAMA_BPE_RE = r"""(?i:'(?:s|t|re|ve|m|ll|d))|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+'?|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"?|[\p{L}\p{M}]+|[\p{N}]| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

# GPT-2 / Llama byte-fallback: each of the 256 bytes is represented by a
# (possibly non-ASCII) codepoint. Printable ASCII maps to itself; the rest
# map into the 256..511 range in byte order. E.g. byte 0x20 (space) -> U+0120 "Ġ".
function bytes_to_unicode()
    printable = Set(vcat(collect(0x21:0x7e), collect(0xa1:0xac), collect(0xae:0xff)))
    bs = Int[]
    cs = Int[]
    n = 0
    for b in 0:255
        push!(bs, b)
        if b in printable
            push!(cs, b)
        else
            push!(cs, 256 + n)
            n += 1
        end
    end
    Dict(bs[i] => cs[i] for i in eachindex(bs))
end

struct BPETokenizer
    id_to_token::Vector{String}            # token id -> string
    byte_id::Dict{Vector{UInt8},Int32}     # BPE-byte sequence -> token id
    merge_rank::Dict{Vector{UInt8},Int32}  # bytes(a) ++ bytes(b) -> merge priority
    byte_repr::Vector{Vector{UInt8}}       # [b+1] = BPE bytes representing byte b
    unicode_to_byte::Dict{Int32,UInt8}     # inverse of bytes_to_unicode
    re::Regex
end

function BPETokenizer(g::GGUFFile)
    md = g.metadata
    @assert get(md, "tokenizer.ggml.model", nothing) == "gpt2" ||
        error("only 'gpt2' (BPE byte-fallback) tokenizers are supported")

    tokens = String[md["tokenizer.ggml.tokens"]...]
    merges = String[md["tokenizer.ggml.merges"]...]

    # the tokens array is NOT indexed by token id; token_list maps id -> position
    if haskey(md, "tokenizer.ggml.token_list")
        token_ids = Int32[Int[md["tokenizer.ggml.token_list"]...]...]
        id_to_token = String[""]
        resize!(id_to_token, length(token_ids))
        for (pos, id) in enumerate(token_ids)
            id_to_token[Int(id) + 1] = tokens[pos]
        end
    else
        token_ids = Int32.(0:length(tokens)-1)
        id_to_token = [tokens...]
    end

    # a token's identity is the UTF-8 bytes of its string
    byte_id = Dict{Vector{UInt8},Int32}()
    for (pos, s) in enumerate(tokens)
        get!(byte_id, collect(codeunits(s)), token_ids[pos])
    end

    # merges are stored in priority order; key = concatenation of the two sides
    merge_rank = Dict{Vector{UInt8},Int32}()
    for (i, m) in enumerate(merges)
        a, bstr = split(m, " ", limit = 2)
        get!(merge_rank, vcat(collect(codeunits(a)), collect(codeunits(bstr))), Int32(i))
    end

    # BPE-byte representation of each of the 256 raw bytes (+ inverse map)
    btu = bytes_to_unicode()
    byte_repr = Vector{Vector{UInt8}}(undef, 256)
    unicode_to_byte = Dict{Int32,UInt8}()
    for b in 0:255
        byte_repr[b+1] = collect(codeunits(string(Char(btu[b]))))
        unicode_to_byte[btu[b]] = UInt8(b)
    end

    BPETokenizer(id_to_token, byte_id, merge_rank, byte_repr, unicode_to_byte, LLAMA_BPE_RE)
end

# ---------------------------------------------------------------------------
# tokenize: pre-tokenize -> convert to BPE bytes -> apply lowest-rank merges -> ids
# ---------------------------------------------------------------------------

# Convert a pre-token piece into its initial sequence of BPE "units".
# Every UTF-8 byte of the text is replaced by its byte-representation
# (e.g. space 0x20 -> "Ġ", em-dash byte 0xE2 -> "â"), matching how the
# vocab strings are stored.
function _piece_units(tok::BPETokenizer, piece::AbstractString)
    units = Vector{Vector{UInt8}}()
    sizehint!(units, ncodeunits(piece))
    for b in codeunits(piece)   # iterate bytes directly — no per-char String alloc
        push!(units, tok.byte_repr[b+1])  # shared vectors: entries are never mutated in place
    end
    units
end

function _bpe_merge(tok::BPETokenizer, seq::Vector{Vector{UInt8}})
    while length(seq) > 1
        best_i, best_rank = 0, typemax(Int32)
        @inbounds for i in 1:length(seq)-1
            r = get(tok.merge_rank, vcat(seq[i], seq[i+1]), typemax(Int32))
            if r < best_rank
                best_rank, best_i = r, i
                best_rank == 1 && break   # can't do better than rank 1
            end
        end
        best_i == 0 && break
        splice!(seq, best_i:best_i+1, [vcat(seq[best_i], seq[best_i+1])])
    end
    seq
end

function tokenize(tok::BPETokenizer, text::AbstractString)
    ids = Int32[]
    for m in eachmatch(tok.re, text)
        seq = _piece_units(tok, m.match)
        _bpe_merge(tok, seq)
        for chunk in seq
            id = get(tok.byte_id, chunk) do
                error("byte-fallback token missing for bytes $chunk")
            end
            push!(ids, id)
        end
    end
    ids
end

# raw token string (spaces appear as "Ġ" etc.)
detokenize(tok::BPETokenizer, id::Int32) = tok.id_to_token[Int(id) + 1]

# decode to real text: map byte-representation chars back to bytes, UTF-8 decode
function detokenize(tok::BPETokenizer, ids::AbstractVector{Int32})
    bytes = UInt8[]
    for id in ids
        for c in tok.id_to_token[Int(id) + 1]
            cp = codepoint(c)
            push!(bytes, cp < 256 ? UInt8(cp) : tok.unicode_to_byte[cp])
        end
    end
    String(bytes)
end

# ---------------------------------------------------------------------------
# Chat templates
# ---------------------------------------------------------------------------

# Llama-3 chat template
# ---------------------------------------------------------------------------
# Matches the model's tokenizer.chat_template exactly:
#   [bos] <|start_header_id|>{role}<|end_header_id|> {content}<|eot_id|>  (per message)
#   <|start_header_id|>assistant<|end_header_id|>␠                      (trailing space)
function chat_prompt(messages::Vector{<:Tuple{String,String}})
    io = IOBuffer()
    for (role, content) in messages
        print(io, "<|start_header_id|>", role, "<|end_header_id|> ",
              strip(content), "<|eot_id|>")
    end
    print(io, "<|start_header_id|>assistant<|end_header_id|> ")
    String(take!(io))
end

# Qwen2 chat template — matches the Jinja template from tokenizer.chat_template:
#   {{'' + message['role'] + '\n' + message['content'] + '</think>\n'}}
# If first message is not system, a default system prompt is prepended.
function chat_prompt_qwen2(messages::Vector{<:Tuple{String,String}})
    io = IOBuffer()
    # If no system message, prepend default (matches GGUF template logic)
    has_system = !isempty(messages) && messages[1][1] == "system"
    if !has_system
        print(io, "system\nYou are a helpful assistant.\n</think>")
    end
    for (role, content) in messages
        print(io, "\n$role\n", strip(content), "\n", "</think>")
    end
    print(io, "\nassistant")
    String(take!(io))
end

# Generic dispatcher that selects the right template by symbol.
function chat_prompt_template(kind::Symbol, messages::Vector{<:Tuple{String,String}})
    if kind === :qwen2
        return chat_prompt_qwen2(messages)
    else
        return chat_prompt(messages)
    end
end

end # module
