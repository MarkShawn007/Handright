# coding: utf-8
"""
This module provides the essential functionality for the whole test suite.
WARNING: Do not change the location of this file!
"""
import os
import subprocess
import sys
import threading
from typing import Callable, List, Sequence

import PIL.ImageFont

_long_text = None


def split_command(command: str) -> List[str]:
    """Parse the CLI's example command with the platform's quoting rules."""
    if os.name != "nt":
        import shlex
        return shlex.split(command)
    import ctypes
    from ctypes import wintypes
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(wintypes.LPWSTR)
    argc = ctypes.c_int()
    argv = parse(command, ctypes.byref(argc))
    if not argv:
        raise ctypes.WinError()
    try:
        return argv[:argc.value]
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(argv, ctypes.c_void_p))


def visually_equal(image1, image2) -> bool:
    return (image1.tobytes() == image2.tobytes()
            and image1.mode == image2.mode
            and image1.size == image2.size)


def abs_path(*paths) -> str:
    return os.path.join(os.path.abspath(os.path.dirname(__file__)), *paths)


def get_short_text() -> str:
    """ Return one short sentence """
    return "我能吞下玻璃而不伤身体。"


def get_long_text() -> str:
    """ Return a article """
    global _long_text
    if _long_text is None:
        with open(abs_path("texts/荷塘月色.txt"), encoding="utf-8") as f:
            _long_text = f.read()
    return _long_text


def get_default_font(size):
    return PIL.ImageFont.truetype(
        font=abs_path("fonts/LXGWWenKai-Regular.ttf"),
        size=size,
    )


def start_interpreters(code: str, stdin: bytes = b"",
                       hash_seeds: Sequence[str] = ("1", "2"),
                       timeout: float = 300) -> Callable[[], List[bytes]]:
    """Start ``code`` in one new interpreter per ``PYTHONHASHSEED``, with the
    repository importable and ``stdin`` as input. They run in the
    background; the returned function waits for them and returns their
    stdouts."""
    root = os.path.dirname(abs_path())
    procs, outputs, threads = [], [], []
    for i, hash_seed in enumerate(hash_seeds):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (root, env.get("PYTHONPATH"))))
        proc = subprocess.Popen(
            [sys.executable, "-c", code], cwd=root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        procs.append(proc)
        outputs.append(None)

        def talk(proc=proc, i=i):
            try:
                outputs[i] = proc.communicate(stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                outputs[i] = proc.communicate()

        threads.append(threading.Thread(target=talk, daemon=True))
        threads[-1].start()

    def wait() -> List[bytes]:
        for thread in threads:
            thread.join()
        for proc, (out, err) in zip(procs, outputs):
            assert proc.returncode == 0, err.decode("utf-8", "replace")
        return [out for out, _ in outputs]

    return wait
