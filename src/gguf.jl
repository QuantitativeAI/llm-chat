module GGUF

using Mmap

export GGUFFile, GGUFTensor, read_gguf, tensor_view, tensor_nbytes,
       GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0

# ggml tensor types we support
const GGML_F32  = 0x00
const GGML_F16  = 0x01
const GGML_Q4_0 = 0x02
const GGML_Q8_0 = 0x08

struct GGUFTensor
    name::String
    dims::Vector{UInt64}   # reversed from file order -> logical (rows, cols, ...)
    dtype::UInt32
    offset::UInt64         # byte offset into the data section
end

struct GGUFFile
    path::String
    data::Vector{UInt8}    # mmap of the whole file (zero-copy)
    data_offset::UInt64    # byte offset where the tensor data section begins
    metadata::Dict{String,Any}
    tensors::Dict{String,GGUFTensor}
end

# ---------------------------------------------------------------------------
# low-level readers (little-endian)
# ---------------------------------------------------------------------------

function read_gguf_string(io::IO)
    len = read(io, UInt64)
    String(read(io, len))
end

# Read a value of a *known* type tag, without a type prefix.
function read_gguf_raw(io::IO, t::UInt32)
    if     t == 0x00 return read(io, UInt8)
    elseif t == 0x01 return read(io, Int8)
    elseif t == 0x02 return read(io, UInt16)
    elseif t == 0x03 return read(io, Int16)
    elseif t == 0x04 return read(io, UInt32)
    elseif t == 0x05 return read(io, Int32)
    elseif t == 0x06 return read(io, Float32)
    elseif t == 0x07 return read(io, UInt8) != 0x00
    elseif t == 0x08 return read_gguf_string(io)
    elseif t == 0x0a return read(io, UInt64)
    elseif t == 0x0b return read(io, Int64)
    elseif t == 0x0c return read(io, Float64)
    else error("unsupported metadata value type 0x$(replace(string(t), "0x" => ""))")
    end
end

# Read a tagged value. Arrays store the element type ONCE, then the count,
# then the raw elements (no per-element type tag!).
function read_gguf_value(io::IO)
    t = read(io, UInt32)
    if t == 0x09
        et = read(io, UInt32)
        n  = read(io, UInt64)
        return [read_gguf_raw(io, et) for _ in 1:n]
    end
    read_gguf_raw(io, t)
end

# ---------------------------------------------------------------------------
# top-level parser
# ---------------------------------------------------------------------------

function read_gguf(path::AbstractString)
    data = Mmap.mmap(path)                         # zero-copy, read-only view of the whole file
    io = IOBuffer(data)

    magic = read(io, UInt32)
    @assert magic == 0x46554747 "not a GGUF file: $(path)"
    version = read(io, UInt32)
    @assert version in (2, 3) "unsupported GGUF version $version"
    n_tensors = read(io, UInt64)
    n_kv      = read(io, UInt64)

    metadata = Dict{String,Any}()
    for _ in 1:n_kv
        key = read_gguf_string(io)
        metadata[key] = read_gguf_value(io)
    end

    tensors = Dict{String,GGUFTensor}()
    for _ in 1:n_tensors
        name  = read_gguf_string(io)
        ndims = read(io, UInt32)
        # dims are stored in reverse order in the file
        dims  = reverse!([read(io, UInt64) for _ in 1:ndims])
        dtype = read(io, UInt32)
        offset = read(io, UInt64)
        tensors[name] = GGUFTensor(name, dims, dtype, offset)
    end

    # tensor offsets are relative to the start of the data section, which is
    # the end of the tensor infos padded up to `general.alignment`
    alignment = UInt64(get(metadata, "general.alignment", 32))
    data_offset = UInt64(ceil(position(io) / alignment) * alignment)

    GGUFFile(path, data, data_offset, metadata, tensors)
end

# ---------------------------------------------------------------------------
# tensor data access
# ---------------------------------------------------------------------------

# bytes per element, or (elements per block, bytes per block) for quants
function tensor_nbytes(t::GGUFTensor)
    ne = prod(t.dims)
    if     t.dtype == GGML_F32  return 4ne
    elseif t.dtype == GGML_F16  return 2ne
    elseif t.dtype == GGML_Q4_0 return 18ne ÷ 32   # 1 f16 scale + 16 quants / 32 elts
    elseif t.dtype == GGML_Q8_0 return 34ne ÷ 32   # 1 f16 scale + 32 i8    / 32 elts
    else error("unsupported tensor dtype $(t.dtype) for tensor $(t.name)")
    end
end

# Zero-copy view of the raw tensor bytes (keeps the mmap alive).
function tensor_view(g::GGUFFile, t::GGUFTensor)
    n = tensor_nbytes(t)
    base = g.data_offset + t.offset
    @boundscheck @assert base + n <= length(g.data) "truncated tensor $(t.name)"
    return @view g.data[Int(base) + 1 : Int(base) + n]
end

end # module
