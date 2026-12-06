"""Host metadata/scalar contract; no device work or mathematical preprocessing."""
import math
import numbers
import struct

# Plain row-major formats; the Stable bridge passes an ND descriptor without copying.
PUBLIC_PLAIN_FORMATS = frozenset((0, 2, 30, 47))


def scalar(value, name, expected, *, fp32=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if fp32:
        try:
            equal = struct.pack("f", result) == struct.pack("f", expected)
        except (OverflowError, struct.error):
            equal = False
    else:
        equal = result == expected
    if not equal:
        raise ValueError(f"{name} must equal {expected}" + (" after FP32 conversion" if fp32 else ""))
    return result


def sequence(values, name):
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a host integer list/tuple or CPU INT64 tensor")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{name} elements must be INT64 integers")
        value = int(value)
        if not -(1 << 63) <= value < (1 << 63):
            raise ValueError(f"{name} element exceeds INT64")
        result.append(value)
    return result


def metadata(tokens, heads, cu, indices):
    if not 1 <= tokens <= 131072 or heads not in (4, 8):
        raise ValueError("FlashKdaFwdC32 requires T=1..131072 and H=4/8")
    if cu is None:
        if indices is not None:
            raise ValueError("chunk_indices requires explicit cu_seqlens")
        return
    if len(cu) not in (2, 4) or cu[0] != 0 or cu[-1] != tokens or any(a >= b for a, b in zip(cu, cu[1:])):
        raise ValueError("unsupported C32 sequence organization: [0,T] or positive three spans")
    ceil32 = lambda n: (n + 31) // 32
    if len(cu) == 4 and ceil32(cu[1]) + ceil32(cu[2] - cu[1]) > ceil32(tokens - cu[2]):
        raise ValueError("unsupported C32 sequence organization: last span needs at least the first two spans' C32 block sum")
    if indices is not None:
        canonical = [value for seq, (a, b) in enumerate(zip(cu, cu[1:]))
                     for chunk in range(ceil32(b - a)) for value in (seq, chunk)]
        if indices != canonical:
            raise ValueError("chunk_indices must equal canonical sequence-major C32 pairs")
