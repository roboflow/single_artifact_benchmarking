"""Keep host-side work outside the sustained ANE load used for latency timing."""
import ctypes
import io
import os
import plistlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from PIL import Image


@cache
def _helper():
    # Only this measurement needs the Apple toolchain. Each process owns its build.
    with tempfile.TemporaryDirectory(prefix="sab-coreml-") as directory:
        library = Path(directory) / "timer.dylib"
        source = Path(__file__).with_name("coreml_serial.m")
        build = subprocess.run(
            ["/usr/bin/xcrun", "clang", "-dynamiclib", "-O2", "-fobjc-arc", str(source),
             "-framework", "Foundation", "-framework", "CoreML", "-framework", "ImageIO", "-framework", "CoreGraphics", "-o", str(library)],
            capture_output=True, text=True,
        )
        if build.returncode:
            raise RuntimeError(f"Building the Core ML timer requires the Xcode Command Line Tools: {build.stderr.strip()}")
        measure = ctypes.CDLL(str(library)).sab_measure_serial
    measure.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                        ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_size_t]
    measure.restype = ctypes.c_int
    return measure


def measure_serial(compiled_path, feed, *, warmups, iterations):
    if iterations < 1 or warmups < 0:
        raise ValueError("iterations must be positive and warmups nonnegative")
    inputs = {}
    for name, value in feed.items():
        if isinstance(value, Image.Image):
            encoded = io.BytesIO()
            value.save(encoded, format="PNG")
            inputs[name] = {"png": encoded.getvalue()}
        else:
            inputs[name] = {"dtype": value.dtype.name, "shape": list(value.shape), "data": value.tobytes(order="C")}
    payload = plistlib.dumps(inputs, fmt=plistlib.FMT_BINARY)
    samples = (ctypes.c_double * iterations)()
    error = ctypes.create_string_buffer(2048)
    rc = _helper()(os.fsencode(compiled_path), payload, len(payload), warmups, iterations, samples, error, len(error))
    if rc:
        raise RuntimeError(f"Core ML serial prediction failed: {error.value.decode(errors='replace')}")
    return list(samples)
