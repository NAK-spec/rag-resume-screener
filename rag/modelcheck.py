"""Is a GGUF file actually loadable, or is it a half-finished download?

`Path.exists()` is not the right question: a download that stalled at 18% of the way
leaves a valid header, and a header is all llama.cpp reads before it starts mapping
tensor data. The file then either dies mid-load or, worse, answers with garbage while
looking like it answered.

The check here needs no ggml type table. Every tensor entry in a GGUF carries the
offset at which its data begins, relative to the start of the tensor-data section, so
the file must be at least `data_start + max(offset) + size_of_the_last_tensor`.
Comparing that floor against the real file size catches every partial download and
cannot accuse a complete one.
"""
import struct
from pathlib import Path

# GGUF v2/v3 metadata value types. Getting these wrong desyncs the walk and turns a
# good file into an unreadable one, so the set is spelled out rather than guessed at.
_M_UINT8, _M_INT8, _M_UINT16, _M_INT16 = 0, 1, 2, 3
_M_UINT32, _M_INT32, _M_FLOAT32, _M_BOOL = 4, 5, 6, 7
_M_STRING, _M_ARRAY, _M_UINT64, _M_INT64, _M_FLOAT64 = 8, 9, 10, 11, 12

_FIXED = {_M_UINT8: 1, _M_INT8: 1, _M_UINT16: 2, _M_INT16: 2, _M_UINT32: 4,
          _M_INT32: 4, _M_FLOAT32: 4, _M_BOOL: 1, _M_UINT64: 8, _M_INT64: 8,
          _M_FLOAT64: 8}
_FMT = {_M_UINT8: "B", _M_INT8: "b", _M_UINT16: "H", _M_INT16: "h",
        _M_UINT32: "I", _M_INT32: "i", _M_FLOAT32: "f", _M_UINT64: "Q",
        _M_INT64: "q", _M_FLOAT64: "d"}

# A metadata array longer than this means the walk has desynced, not that the model
# has a million-layer tensor. Bail out instead of returning a wrong answer.
_SANITY_MAX = 5_000_000


class ModelFileError(Exception):
    """The file is not a GGUF this reader can interpret."""


def _u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def _string(f):
    n = _u64(f)
    if n > _SANITY_MAX:
        raise ModelFileError("string length %d at offset %d: header desynced" % (n, f.tell()))
    return f.read(n)


def _skip_value(f, type_id, depth=0):
    if depth > 8:
        raise ModelFileError("metadata arrays nested too deeply")
    if type_id in _FIXED:
        f.read(_FIXED[type_id])
        return
    if type_id == _M_STRING:
        _string(f)
        return
    if type_id == _M_ARRAY:
        elem = struct.unpack("<I", f.read(4))[0]
        n = _u64(f)
        if n > _SANITY_MAX:
            raise ModelFileError("array of %d at offset %d: header desynced" % (n, f.tell()))
        for _ in range(n):
            _skip_value(f, elem, depth + 1)
        return
    raise ModelFileError("unknown metadata type %d at offset %d" % (type_id, f.tell()))


def read_tensor_offsets(path):
    """(n_tensors, data_start, largest_tensor_offset, declared_alignment) for a GGUF.

    `data_start` is where tensor blobs begin on disk: the end of the header rounded up
    to the file's own alignment (32 bytes unless the header says otherwise).
    """
    path = Path(path)
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ModelFileError("%s is not a GGUF file" % path.name)
        version = struct.unpack("<I", f.read(4))[0]
        if version not in (2, 3):
            raise ModelFileError("%s: GGUF v%d not supported" % (path.name, version))
        n_tensors = _u64(f)
        n_kv = _u64(f)
        if n_tensors > _SANITY_MAX or n_kv > _SANITY_MAX:
            raise ModelFileError("%s: implausible header counts" % path.name)
        alignment = 32
        for _ in range(n_kv):
            key = _string(f).decode("utf-8", "replace")
            type_id = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and type_id in _FIXED:
                here = f.tell()
                alignment = struct.unpack("<" + _FMT[type_id], f.read(_FIXED[type_id]))[0]
                f.seek(here)
            _skip_value(f, type_id)
        top = 0
        for _ in range(n_tensors):
            _string(f)                                   # tensor name
            n_dims = struct.unpack("<I", f.read(4))[0]
            if n_dims > 8:
                raise ModelFileError("%s: tensor with %d dimensions" % (path.name, n_dims))
            f.read(8 * n_dims)                           # dims
            f.read(4)                                    # ggml dtype
            top = max(top, _u64(f))                      # offset into the data section
        header_end = f.tell()
    if alignment < 1:
        raise ModelFileError("%s: bad alignment %d" % (path.name, alignment))
    data_start = (header_end + alignment - 1) // alignment * alignment
    return n_tensors, data_start, top, alignment


def minimum_bytes(path):
    """The smallest file that could hold the tensors this header declares."""
    _, data_start, top, _ = read_tensor_offsets(path)
    return data_start + top


def status(path):
    """('missing' | 'unreadable' | 'truncated' | 'ok', human detail).

    'truncated' means the header promises tensor data that is not in the file. It does
    not claim a complete file is correct -- only that this one cannot be loaded.
    """
    path = Path(path)
    if not path.exists():
        return "missing", "no file at %s" % path
    try:
        n_tensors, data_start, top, align = read_tensor_offsets(path)
    except ModelFileError as exc:
        return "unreadable", str(exc)
    size = path.stat().st_size
    floor = data_start + top
    if size < floor:
        return "truncated", ("%s holds %s but its %d tensors ask for at least %s "
                             "(short by %s) -- re-download it"
                             % (path.name, _mb(size), n_tensors, _mb(floor),
                                _mb(floor - size)))
    return "ok", "%s, %d tensors, %s on disk" % (path.name, n_tensors, _mb(size))


def _mb(n):
    return "%.0f MB" % (n / 1e6) if n < 1e9 else "%.2f GB" % (n / 1e9)
