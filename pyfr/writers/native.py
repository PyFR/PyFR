from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import fcntl
import os
import struct
import sys
import time
import uuid

import h5py
import numpy as np

from pyfr._version import __version__
from pyfr.ctypesutil import get_libc_function
from pyfr.mpiutil import (Gatherer, autofree, first_coll, get_comm_rank_root,
                          get_node_comm, mpi, scal_coll)
from pyfr.quadrules import get_quadrule
from pyfr.shapes import BaseShape
from pyfr.util import FilePathGen, first, mv, pwrite_all, subclass_where


class NativeWriter:
    # Lustre constants
    LL_IOC_LOV_SETSTRIPE = 0x4008669a
    LOV_MAX_STRIPE_COUNT = 2000
    LOV_USER_MAGIC_V1 = 0x0bd10bd0
    LOV_USER_MAGIC_V3 = 0x0bd30bd0
    O_LOV_DELAY_CREATE = 0x1002100

    # Executor to serialise writes across all instances
    _executor = None

    def __init__(self, mesh, cfg, fpdtype, basedir, basename, prefix, *,
                 extn='.pyfrs', isrestart=False, timeout=0):
        comm, rank, root = get_comm_rank_root()

        self.cfg = cfg
        self.ndims = mesh.ndims
        self.basedir = basedir
        self.extn = extn
        self.prefix = prefix
        self.fpdtype = fpdtype
        self.timeout = timeout

        # Compute global element counts
        counts = np.array([len(mesh.eidxs.get(et, [])) for et in mesh.etypes])
        comm.Allreduce(mpi.IN_PLACE, counts, op=mpi.SUM)
        self._global_ecounts = dict(zip(mesh.etypes, counts.tolist()))

        # Append the relevant extension
        if not basename.endswith(extn):
            basename += extn

        # Output counter (incremented each time write() is called)
        if rank == root:
            self.fgen = FilePathGen(basedir, basename, isrestart)

        # Query the file system type
        self.fstype = self._get_fstype(basedir)

        # Determine if to perform serial or parallel writes
        single_node = get_node_comm(comm).size == comm.size
        is_parallel = self.fstype == 'lustre' or single_node
        if is_parallel and 'PYFR_FORCE_SERIAL_IO' not in os.environ:
            self._get_writefn = self._get_writefn_parallel

            # Stripe auto-configuration
            self._auto_stripe = 'PYFR_DISABLE_LUSTRE_STRIPE' not in os.environ
        else:
            self._get_writefn = self._get_writefn_serial
            self._auto_stripe = False

            # Private communicator for serial writes
            self._scomm = autofree(comm.Dup())

        # Pending asynchronous write operations
        self._aqueue = []

    @classmethod
    def _submit(cls, wfn):
        if cls._executor is None:
            cls._executor = ThreadPoolExecutor(max_workers=1)

        return cls._executor.submit(wfn)

    @staticmethod
    def from_integrator(intg, basedir, basename, prefix, *, extn='.pyfrs',
                        fpdtype=None, timeout=0):
        _ftype = fpdtype or intg.backend.fpdtype
        return NativeWriter(intg.system.mesh, intg.cfg, _ftype, basedir,
                            basename, prefix, extn=extn,
                            isrestart=intg.isrestart, timeout=timeout)

    @staticmethod
    def _get_fstype(basedir):
        if sys.platform == 'linux':
            fstypes = {
                0x00006969: 'nfs',
                0x0bd00bd0: 'lustre'
            }

            buf = (ctypes.c_int * 128)()
            get_libc_function('statfs')(str(basedir).encode(), buf)

            return fstypes.get(buf[0], None)

        return None

    def _create_file(self, path):
        _, rank, root = get_comm_rank_root()

        if self.fstype == 'lustre' and self._auto_stripe and rank == root:
            # Lustre pool name
            pool = None

            # Estimate the total file size in bytes
            nb = sum(n*dt.itemsize for *_, dt, n, _ in self._einfo.values())

            # Stripe size, count, and offset
            ssize = 128*1024**2
            ns = max(1, -(-nb // ssize))
            scount = 2**16 - 1 if ns > self.LOV_MAX_STRIPE_COUNT else ns
            soff = 2**16 - 1

            magic = self.LOV_USER_MAGIC_V3 if pool else self.LOV_USER_MAGIC_V1
            flags = (os.O_CREAT | os.O_EXCL | os.O_WRONLY
                     | self.O_LOV_DELAY_CREATE)

            try:
                # Create the file with the special delay-create flag
                try:
                    fd = os.open(path, flags)
                except OSError as e:
                    if e.errno == errno.EEXIST:
                        os.remove(path)
                        fd = os.open(path, flags)
                    else:
                        raise

                # Issue an ioctl to set the stripe parameters
                try:
                    arg = struct.pack('=IIQQIHH', magic, 1, 0, 0, ssize,
                                      scount, soff)
                    if pool:
                        arg += pool.encode()[:15].ljust(16, b'\0')

                    fcntl.ioctl(fd, self.LL_IOC_LOV_SETSTRIPE, arg)
                finally:
                    os.close(fd)
            except OSError:
                pass

    def set_shapes_eidxs(self, shapes, eidxs, field_groups, aux_fields={}):
        comm, _, _ = get_comm_rank_root()

        # Merge aux_fields across ranks
        aux_fields = {k: v
                      for a in comm.allgather(aux_fields)
                      for k, v in a.items()}

        # Prepare the element information
        self._einfo = {}
        self._futures = {}
        for etype, gcount in self._global_ecounts.items():
            # See if any ranks want to write elements of this type
            if (eshape := first_coll(comm, shapes.get(etype), None)):
                # Create a gatherer for this element type
                idxs = eidxs.get(etype, [])
                gatherer = Gatherer(comm, idxs)

                # Determine the final shape of the element array
                shape = (gatherer.tot, *eshape)

                # Determine the polynomial order
                ecls = subclass_where(BaseShape, name=etype)
                order = ecls.order_from_npts(shape[2])

                # See if the element is being subset
                subset = gatherer.tot != gcount

                # Also get the associated nodal points
                rname = self.cfg.get(f'solver-elements-{etype}', 'soln-pts')
                upts = get_quadrule(etype, rname, shape[2]).pts

                # Build nested compound dtype for this element type
                dtype = self._build_dtype(field_groups, shape[2],
                                          aux_fields.get(etype, []))

                ek = f'p{order}-{etype}'
                self._einfo[ek] = (gatherer, subset, etype, dtype, shape[0],
                                   upts)

                # Create a persistent future for this element type
                self._futures[ek] = gatherer.future((), dtype)

    def _build_dtype(self, field_groups, nupts, aux):
        groups = []

        # Data field groups
        for gname, fnames in field_groups.items():
            fshape = (self.ndims, nupts) if gname == 'grad' else (nupts,)
            groups.append((gname, [(f, self.fpdtype, fshape) for f in fnames]))

        # Auxiliary group
        afields = [('part-id', np.int64)]
        for name, shape, dtype in aux:
            dtype = dtype or self.fpdtype
            afields.append((name, dtype, shape) if shape else (name, dtype))
        groups.append(('aux', afields))

        return np.dtype(groups)

    def _poll(self, timeout):
        comm, rank, root = get_comm_rank_root()

        while self._aqueue:
            fut, tstart, tname, path, callback = self._aqueue[0]
            done = fut.done()
            if done or time.monotonic() - tstart >= timeout:
                fut.result()
                done = True

            # See if everyone is done
            if scal_coll(comm.Allreduce, int(done), op=mpi.LAND):
                self._aqueue.pop(0)

                # Have the root rank move the file into place
                if rank == root:
                    mv(tname, path)

                # Fire off any user-provided callback
                if callback is not None:
                    callback(path)
            else:
                break

    def probe(self):
        self._poll(self.timeout)

    def flush(self):
        self._poll(0.0)

    def _pack_element_data(self, data, dtype, rank):
        aux = data.get('aux', {})
        groups = {k: v for k, v in data.items() if k != 'aux'}

        neles = len(first(groups.values()))
        arr = np.empty(neles, dtype=dtype)

        # Data field groups
        for gname, gdata in groups.items():
            for fname, fdata in zip(dtype[gname].names, gdata.swapaxes(0, 1)):
                arr[gname][fname] = fdata

        # Auxiliary group
        arr['aux']['part-id'] = rank
        for name, adata in aux.items():
            arr['aux'][name] = adata

        return arr

    def write(self, data, metadata=None, callback=None, *, path_args={},
              path_group={}):
        comm, rank, root = get_comm_rank_root()

        if metadata:
            if rank != root:
                raise ValueError('Metadata must be written by the root rank')

            metadata = dict(metadata, creator=f'pyfr {__version__}', version=2)

            # Convert all strings to arrays
            for k, v in metadata.items():
                if isinstance(v, str):
                    metadata[k] = np.array(v, dtype='S')

        # Determine the temporary and final output paths
        if rank == root:
            path = self.fgen(path_group, **path_args)
            tname = self.basedir / f'pyfr-{uuid.uuid4()}{self.extn}'
        else:
            path = tname = None

        path, tname = comm.bcast((path, tname), root=root)

        # Pack and gather the solution data into contiguous arrays
        futures = {}
        for ek, (_, _, etype, dtype, *_) in self._einfo.items():
            soln = data.get(etype)

            if soln is not None:
                arr = self._pack_element_data(soln, dtype, rank)
            else:
                arr = np.empty(0, dtype=dtype)

            futures[ek] = self._futures[ek].start(arr)

        # Prepare the output file
        doffs = self._prepare_file(tname, metadata)

        # Wait for gathers to complete
        gdata = {ek: f.wait() for ek, f in futures.items()}

        # Obtain the relevant low-level writer function
        wfn = self._get_writefn(tname, gdata, doffs)

        # Enqueue the write operation
        fut = self._submit(wfn)
        self._aqueue.append((fut, time.monotonic(), tname, path, callback))

        # If synchronous then flush immediately
        if not self.timeout:
            self.flush()

    def _iter_bufs(self, data, callback):
        for ek, (gatherer, subset, *_) in self._einfo.items():
            callback(ek, data[ek], gatherer.off)

            # If the element has been subset then write the index data
            if subset:
                callback(f'{ek}-idxs', gatherer.ridx, gatherer.off)

    def _get_writefn_parallel(self, path, data, doffs):
        # Main writing function
        def write():
            # Open the file for writing
            fd = os.open(path, os.O_WRONLY)

            # Callback to write out individual arrays at offsets
            def write_off(k, v, n):
                if len(v):
                    off = doffs[k] + n*(v.nbytes // len(v))

                    pwrite_all(fd, off, np.ascontiguousarray(v))

            try:
                self._iter_bufs(data, write_off)
            finally:
                os.close(fd)

        return write

    def _get_writefn_serial(self, path, data, doffs):
        comm, rank, root = get_comm_rank_root()
        wbufs = []

        # Helper function for extracting data about buffers
        def add_buf(k, v, n):
            if len(v):
                wbufs.append((doffs[k] + n*(v.nbytes // len(v)), v.nbytes, v))

        # Determine what buffers we need to write
        self._iter_bufs(data, add_buf)

        # Sort our buffers by their offset
        wbufs.sort()

        # Collate this data to the root rank
        bufs = comm.gather([(off, nb) for off, nb, _ in wbufs], root=root)

        if rank == root:
            # Prepare the final buffer list
            iwbufs = (b for _, _, b in wbufs)
            bufs = [(*rbinfo, r)
                    for r, rbufs in enumerate(bufs)
                    for rbinfo in rbufs]

            def write():
                # Open the file for writing
                with open(path, 'r+b') as f:
                    # Write the buffers to the file in order
                    for off, nb, r in sorted(bufs):
                        if r == root:
                            b = next(iwbufs)
                        else:
                            b = np.empty(nb, dtype=np.uint8)
                            self._scomm.Recv(b, r)

                        f.seek(off)
                        f.write(memoryview(np.ascontiguousarray(b)))
        else:
            def write():
                # Send each of our buffers to the root rank for writing
                for _, _, b in wbufs:
                    self._scomm.Send(
                        np.ascontiguousarray(b.view(np.uint8)), root
                    )

        return write

    def _prepare_file(self, path, metadata):
        comm, rank, root = get_comm_rank_root()

        # Perform any pre-creation activities
        self._create_file(path)

        # Have the root rank lay down the structure of the file
        if rank == root:
            doffs = {}

            with h5py.File(path, 'w', libver='latest') as f:
                # Write the metadata
                for k, v in metadata.items():
                    f[k] = v

                # Create the datasets
                g = f.create_group(self.prefix)
                for ek, einfo in self._einfo.items():
                    _, subset, _, dtype, neles, upts = einfo
                    g.create_dataset(ek, (neles,), dtype)
                    g[ek].attrs['pts'] = upts

                    if subset:
                        g.create_dataset(f'{ek}-idxs', (neles,), np.int64)

                # Obtain the offsets of these datasets
                for k, v in g.items():
                    v[(-1,)*v.ndim] = 0
                    doffs[k] = v.id.get_offset()

            return comm.bcast(doffs, root=root)
        else:
            return comm.bcast(None, root=root)
