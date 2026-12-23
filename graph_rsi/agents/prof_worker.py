"""One Linux process. Load libraries and inherited read-only files before locking down syscalls."""
import bisect
import collections
import csv
import ctypes
import datetime
import errno
import functools
import heapq
import itertools
import json
import math
import operator
import os
import re
import resource
import statistics
import sys


def restrict():
    for kind, limit in ((resource.RLIMIT_AS, 512 << 20), (resource.RLIMIT_CPU, 45),
                        (resource.RLIMIT_FSIZE, 32769), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(kind, (limit, limit))
    # Resolve by name on the actual architecture (Ascend aarch64 or a Linux test host).
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    context = lib.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not context:
        raise RuntimeError("Cannot initialize seccomp")
    calls = ("read write close lseek fstat brk mmap munmap mremap madvise mprotect "
             "rt_sigreturn rt_sigaction rt_sigprocmask sigaltstack futex clock_gettime "
             "getpid gettid exit exit_group")
    for name in calls.split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(context, 0x7FFF0000, nr, 0):  # SCMP_ACT_ALLOW
            raise RuntimeError("Cannot configure seccomp")
    if lib.seccomp_load(context):
        raise RuntimeError("Cannot enable seccomp")


def _events(stream):
    """Decode a top-level JSON array incrementally, including records split across chunks."""
    decoder = json.JSONDecoder()
    buf = stream.read(65536).lstrip()
    if not buf.startswith("["):
        raise ValueError("Expected a trace array")
    pos = 1
    first = True
    while True:
        if len(buf) - pos < 4096:
            buf = buf[pos:] + stream.read(65536)
            pos = 0
        while pos < len(buf) and buf[pos].isspace():
            pos += 1
        if buf[pos:pos + 1] == "]":
            return
        if not first:
            if buf[pos:pos + 1] != ",":
                raise ValueError("Expected comma in trace array")
            pos += 1
        first = False
        while pos < len(buf) and buf[pos].isspace():
            pos += 1
        while True:
            try:
                event, pos = decoder.raw_decode(buf, pos)
                break
            except json.JSONDecodeError:
                more = stream.read(65536)
                if not more or len(buf) - pos > 16 << 20:
                    raise ValueError("Invalid or oversized trace event") from None
                buf, pos = buf[pos:] + more, 0
        yield event


def main():
    request = json.load(sys.stdin.buffer)
    streams = [os.fdopen(fd, encoding="utf-8-sig", newline="") for fd in request["fds"]]
    namespace = {m.__name__: m for m in (csv, collections, statistics, math, itertools, functools,
                                          heapq, bisect, re, operator, datetime, json)}

    def stream(i):
        if type(i) is not int or not 0 <= i < len(streams):
            raise IndexError("Expected zero-based input index")
        streams[i].seek(0)
        return streams[i]

    def rows(i):
        reader = csv.DictReader(stream(i), strict=True)
        reader.fieldnames = [s.strip() for s in reader.fieldnames or ()]
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Invalid header")
        for line in reader:
            if None in line or None in line.values():
                raise ValueError("CSV width mismatch")
            yield line

    namespace.update(rows=rows, stream=stream, events=lambda i: _events(stream(i)), __name__="__main__")
    try:
        restrict()
    except Exception:
        print("Unable to isolate Python analysis. Check libseccomp.so.2 and resource limits.")
        return 2
    try:
        exec(compile(request["source"], "<prof>", "exec"), namespace)
        return 0
    except BaseException as exc:
        tb = exc.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        print(f"{type(exc).__name__} at line {tb.tb_lineno}: {str(exc)[:500]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
