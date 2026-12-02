module Config

using TOML

export load_config, apply_overrides, DEFAULTS

# ---------------------------------------------------------------------------
# Default model configuration — overrides any subset of these via a config
# file (TOML) or CLI arguments.
# ---------------------------------------------------------------------------

struct ModelConfig
    path::String
    max_seq::Int
    temperature::Float32
    top_k::Int
    top_p::Float32
    max_tokens::Int
    arch::String                        # "llama" | "qwen2" (auto-detected from GGUF)
    chat_template::Symbol               # :llama3 | :qwen2
end

# Keyword constructor so callers can pass named args freely.
function ModelConfig(; path, max_seq, temperature, top_k, top_p, max_tokens, arch, chat_template)
    ModelConfig(path, max_seq, temperature, top_k, top_p, max_tokens, arch, chat_template)
end

const DEFAULTS = ModelConfig(
    path            = "/mnt/models/llama/Llama-3.2-1B-Instruct-Q8_0.gguf",
    max_seq         = 2048,
    temperature     = 0.8f0,
    top_k           = 40,
    top_p           = 0.9f0,
    max_tokens      = 256,
    arch            = "llama",
    chat_template   = :llama3,
)

# ---------------------------------------------------------------------------
# Load config from a TOML file, falling back to defaults for missing keys.
# Uses Julia's built-in TOML (standard library, no extra deps).
# ---------------------------------------------------------------------------

function load_config(path::AbstractString)
    isfile(path) || return deepcopy(DEFAULTS)
    raw = TOML.parsefile(path)

    function get_str(k, default)
        v = get(raw, k, default)
        return v isa AbstractString ? v : string(v)
    end
    function get_int(k, default)
        v = get(raw, k, default)
        return v isa Integer ? Int(v) : default
    end
    function get_float(k, default)
        v = get(raw, k, default)
        return Float32(v isa Number ? v : default)
    end

    ModelConfig(
        path            = get_str("model_path",    DEFAULTS.path),
        max_seq         = get_int("max_seq",       DEFAULTS.max_seq),
        temperature     = get_float("temperature", DEFAULTS.temperature),
        top_k           = get_int("top_k",         DEFAULTS.top_k),
        top_p           = get_float("top_p",       DEFAULTS.top_p),
        max_tokens      = get_int("max_tokens",    DEFAULTS.max_tokens),
        arch            = get_str("arch",          DEFAULTS.arch),
        chat_template   = Symbol(get_str("chat_template", string(DEFAULTS.chat_template))),
    )
end

# ---------------------------------------------------------------------------
# Merge CLI arg overrides on top of a config.
# Keys present in `overrides` replace the corresponding config values.
# ---------------------------------------------------------------------------

function apply_overrides(cfg::ModelConfig, overrides::Dict{Symbol,Any})
    ModelConfig(
        path            = get(overrides, :path,            cfg.path),
        max_seq         = get(overrides, :max_seq,         cfg.max_seq),
        temperature     = Float32(get(overrides, :temperature, cfg.temperature)),
        top_k           = get(overrides, :top_k,           cfg.top_k),
        top_p           = Float32(get(overrides, :top_p,    cfg.top_p)),
        max_tokens      = get(overrides, :max_tokens,      cfg.max_tokens),
        arch            = get(overrides, :arch,            cfg.arch),
        chat_template   = Symbol(get(overrides, :chat_template, string(cfg.chat_template))),
    )
end

end # module
