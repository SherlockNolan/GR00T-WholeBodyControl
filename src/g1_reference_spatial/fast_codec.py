"""Thread-safe calls to the installed Zstandard C library; no training-env changes."""

import ctypes
import ctypes.util

_lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
_lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
_lib.ZSTD_compressBound.restype = ctypes.c_size_t
_lib.ZSTD_compress.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
_lib.ZSTD_compress.restype = ctypes.c_size_t
_lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
_lib.ZSTD_decompress.restype = ctypes.c_size_t
_lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
_lib.ZSTD_isError.restype = ctypes.c_uint


def compress(value):
    source = ctypes.create_string_buffer(value)
    capacity = _lib.ZSTD_compressBound(len(value))
    target = ctypes.create_string_buffer(capacity)
    size = _lib.ZSTD_compress(target, capacity, source, len(value), 1)
    if _lib.ZSTD_isError(size):
        raise ValueError("Zstandard encode failed")
    return target.raw[:size]


def decompress(value, size):
    if not 0 <= size <= 128 * 1024**2:
        raise ValueError("Invalid frozen feature shape")
    source = ctypes.create_string_buffer(value)
    target = ctypes.create_string_buffer(size)
    result = _lib.ZSTD_decompress(target, size, source, len(value))
    if _lib.ZSTD_isError(result) or result != size:
        raise ValueError("Zstandard decode failed")
    return target.raw
