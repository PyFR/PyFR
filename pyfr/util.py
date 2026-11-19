from ctypes import c_void_p
import functools as ft
import gc
import hashlib
import itertools as it
import os
from pathlib import Path
import pickle
import re
import shutil
import string
import sys

from pyfr.ctypesutil import get_libc_function


class tty:
    _active = sys.stdout.isatty()
    bold = '\033[1m' if _active else ''
    rev = '\033[7m' if _active else ''
    green = '\033[32m' if _active else ''
    red = '\033[31m' if _active else ''
    cyan = '\033[36m' if _active else ''
    reset = '\033[0m' if _active else ''


class silence:
    def __init__(self, stdout=os.devnull, stderr=os.devnull):
        self.outfiles = (stdout, stderr)
        self.combine = (stdout == stderr)

        # Acquire a handle to fflush from libc
        self.libc_fflush = get_libc_function('fflush')
        self.libc_fflush.argtypes = [c_void_p]

    def __enter__(self):
        import sys
        self.sys = sys

        # Flush
        sys.__stdout__.flush()
        sys.__stderr__.flush()

        # Save
        self.saved_streams = [sys.__stdout__, sys.__stderr__]
        self.fds = [s.fileno() for s in self.saved_streams]
        self.saved_fds = [os.dup(f) for f in self.fds]

        # Open the redirects
        if self.combine:
            self.new_streams = [open(self.outfiles[0], 'wb', 0)]*2
        else:
            self.new_streams = [open(f, 'wb', 0) for f in self.outfiles]

        self.new_fds = [s.fileno() for s in self.new_streams]

        # Replace
        os.dup2(self.new_fds[0], self.fds[0])
        os.dup2(self.new_fds[1], self.fds[1])

    def __exit__(self, *args):
        sys = self.sys

        # Flush
        self.libc_fflush(None)

        # Restore
        os.dup2(self.saved_fds[0], self.fds[0])
        os.dup2(self.saved_fds[1], self.fds[1])

        sys.stdout, sys.stderr = self.saved_streams

        # Clean up
        self.new_streams[0].close()
        self.new_streams[1].close()

        os.close(self.saved_fds[0])
        os.close(self.saved_fds[1])


def nogc(fn):
    @ft.wraps(fn)
    def newfn(*args, **kwargs):
        enabled = gc.isenabled()
        gc.disable()

        try:
            return fn(*args, **kwargs)
        finally:
            if enabled:
                gc.enable()

    return newfn


def merge_intervals(ivals, tol=1e-5):
    ivals = sorted(ivals, reverse=True)
    mivals = [ivals.pop()]

    while ivals:
        lstart, lend = mivals[-1]
        cstart, cend = ivals.pop()

        if cstart < lend:
            raise ValueError('Overlapping range')

        if abs(cstart - lend) < tol:
            mivals[-1] = (lstart, cend)
        else:
            mivals.append((cstart, cend))

    return mivals


class DisjointSet:
    def __init__(self):
        self._parent = {}

    def find(self, i):
        p = self._parent
        while (pi := p.get(i)) is not None and pi != i:
            p[i] = i = p.get(pi, pi)

        return i

    def union(self, i, j):
        if (ri := self.find(i)) != (rj := self.find(j)):
            self._parent[rj] = ri

    def merges(self):
        return {i: r for i in self._parent if (r := self.find(i)) != i}


def first(v, *args):
    return next(iter(v), *args)


def subclasses(cls, just_leaf=False):
    sc = cls.__subclasses__()
    ssc = [g for s in sc for g in subclasses(s, just_leaf)]

    return [s for s in sc if not just_leaf or not s.__subclasses__()] + ssc


def subclass_where(cls, **kwargs):
    for s in subclasses(cls):
        for k, v in kwargs.items():
            if not hasattr(s, k) or getattr(s, k) != v:
                break
        else:
            return s

    attrs = ', '.join(f'{k} = {v}' for k, v in kwargs.items())
    raise KeyError(f'No subclasses of {cls.__name__} with attrs == ({attrs})')


def subclasses_where(cls, **kwargs):
    return [s for s in subclasses(cls)
            if all(hasattr(s, k) and getattr(s, k) == v
                   for k, v in kwargs.items())]


def ndrange(*args):
    return it.product(*map(range, args))


def digest(*args, hash='sha256'):
    class Hasher:
        def __init__(self, hash):
            self.h = getattr(hashlib, hash)()

        def write(self, b):
            self.h.update(b)

        def __str__(self):
            return self.h.hexdigest()

    h = Hasher(hash)
    pickle.dump(args, h)
    return str(h)


def rm(path):
    if path.is_file() or path.is_symlink():
        path.unlink()
    else:
        shutil.rmtree(path)


def mv(src, dst):
    shutil.move(src, dst)


def pwrite_all(fd, off, buf):
    # Obtain a byte-wise view of the buffer so partial writes can be resumed
    view = memoryview(buf).cast('B')

    ix = 0
    while ix < len(view):
        nb = os.pwrite(fd, view[ix:], off + ix)
        if nb == 0:
            raise OSError('Unable to write data')

        ix += nb


def match_paired_paren(delim, n=5):
    open, close = delim
    ocset = f'[^{close}{open}]'

    lft = rf'{ocset}*?(?:\{open}'
    mid = rf'{ocset}*?'
    rgt = rf'\{close}{ocset}*?)*?'

    return lft*n + mid + rgt*n


def paren_depths(s, opens='([{', closes=')]}'):
    depth = 0
    for c in s:
        depth += (c in opens) - (c in closes)
        yield c, depth


def expand_braces(spec):
    # Expand brace enumerations
    if not (m := re.search(r'\{([^{}]*)\}', spec)):
        yield spec
        return

    parts = [p.strip() for p in m[1].split(',')]
    if not all(parts) or len(set(parts)) != len(parts):
        raise ValueError(f'Invalid brace enumeration: {spec}')

    for part in parts:
        yield from expand_braces(spec[:m.start()] + part + spec[m.end():])


class CSVStream:
    def __init__(self, fname, *, header=None, nflush=100, reset=False):
        # Append the '.csv' extension
        if not fname.endswith('.csv'):
            fname += '.csv'

        # Open file for appending
        self.outf = open(fname, 'w' if reset else 'a')

        # Output a header if required
        if self.outf.tell() == 0 and header:
            print(header, file=self.outf)

        self.nprint = 0
        self.nflush = nflush

    def __call__(self, *args):
        print(*args, sep=',', file=self.outf)

        # Check if flush needed
        self.nprint += 1
        if self.nprint % self.nflush == 0:
            self.outf.flush()


class FilePathGen:
    _fmt = string.Formatter()

    def __init__(self, basedir, basename, restore=False, extn=''):
        self.basedir = Path(basedir)
        self.basename = basename
        self.extn = '' if basename.endswith(extn) else extn

        self._tokens = list(self._fmt.parse(basename))
        self.fields = {f for _, f, _, _ in self._tokens if f}
        self._ns = {}

        # See if the basename appears to depend on {n}
        if restore and 'n' in self.fields:
            self._files = os.listdir(self.basedir)
        else:
            self._files = []

    def _eval_group(self, group):
        gvals = {}
        for _, f, s, c in self._tokens:
            if f in group:
                v = self._fmt.convert_field(group[f], c)
                gvals[f, s, c] = self._fmt.format_field(v, s)

        return gvals

    def _restore_n(self, gvals):
        # Build a regex matching existing files for this group
        parts = []
        for lit, f, s, c in self._tokens:
            parts.append(re.escape(lit))
            if f == 'n':
                parts.append(r'(\s*\d+\s*)')
            elif (f, s, c) in gvals:
                parts.append(re.escape(gvals[f, s, c]))
            elif f:
                parts.append(r'(?:.*?)')

        pat = ''.join(parts) + re.escape(self.extn)

        # Find the next unused counter value among matching files
        ns = 0
        for f in self._files:
            if (m := re.fullmatch(pat, f)):
                ns = max(ns, int(m[1]) + 1)

        return ns

    def __call__(self, group={}, /, **kwargs):
        # Supply a per-group counter when the basename uses {n}
        if 'n' in self.fields:
            gvals = self._eval_group(group)
            gkey = tuple(gvals.items())

            # Look up or restore the output counter for this group
            if (n := self._ns.get(gkey)) is None:
                n = self._restore_n(gvals) if self._files else 0

            kwargs['n'] = n
            self._ns[gkey] = n + 1

        return self.basedir / self.basename.format(**group, **kwargs)
