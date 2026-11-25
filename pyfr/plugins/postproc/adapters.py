from collections import namedtuple
from functools import cached_property

import numpy as np

from pyfr.metrics import MeshMetrics
from pyfr.shapes import BaseShape
from pyfr.util import subclass_where


FaceInfo = namedtuple('FaceInfo', 'etype fidx svpts')


class PostProcData:
    def __init__(self, source, pvars, ploc):
        self.source = source
        self.cfg = source.cfg
        self.pvars = pvars
        self.ploc = ploc
        self.fields = {}

    @property
    def ndims(self):
        return self.source.ndims

    @property
    def has_grads(self):
        return any(n.startswith('grad_') for n in self.pvars)

    @property
    def has_laps(self):
        return any(n.startswith('lap_') for n in self.pvars)

    def __getitem__(self, name):
        return self.pvars[name]

    def stack(self, names):
        return np.stack([self.pvars[n] for n in names], axis=-1)

    def unstack(self, names, vals):
        for n, v in zip(names, np.moveaxis(vals, -1, 0)):
            self.pvars[n][:] = v


class BoundaryPostProcData(PostProcData):
    def __init__(self, source, pvars, ploc, spts, curved, finfo):
        super().__init__(source, pvars, ploc)

        self._spts = spts
        self._curved = curved
        self._finfo = finfo

    @cached_property
    def _shape(self):
        cls = subclass_where(BaseShape, name=self._finfo.etype)
        return cls(len(self._spts), self.cfg)

    @cached_property
    def _metrics(self):
        return MeshMetrics(self._shape, self._spts, self._curved)

    @cached_property
    def pnorm(self):
        pn = self._metrics.pnorm_at(self._finfo.svpts, self._finfo.fidx)

        return pn.transpose(2, 0, 1)

    @cached_property
    def normals(self):
        return self.pnorm / np.linalg.norm(self.pnorm, axis=0)

    @cached_property
    def boundary_dist(self):
        # Reference-space distance identifies interior solution points
        shape = self._shape
        _, proj, norm = shape.faces[self._finfo.fidx]

        norm = norm / np.linalg.norm(norm)
        face_pt = proj(*([0]*(shape.ndims - 1)))
        t = (face_pt - shape.upts) @ norm

        # Physical positions of the interior solution points
        op = shape.sbasis.nodal_basis_at(shape.upts[t != 0])
        r = op @ self._spts.reshape(op.shape[1], -1)
        x_upt = r.reshape(op.shape[0], *self._spts.shape[1:])

        # Take the surface points and unit normals in the frame of the mesh
        ploc = self._metrics.ploc_at(self._finfo.svpts).swapaxes(1, 2)
        unorm = self.pnorm / np.linalg.norm(self.pnorm, axis=0)

        # Offset of each interior point from each surface point
        dx = x_upt[:, None] - ploc[None]

        # Distance along the local surface normal at each surface point
        dist = np.abs(np.einsum('ipek,kpe->ipe', dx, unorm))

        return dist.min(axis=0)
