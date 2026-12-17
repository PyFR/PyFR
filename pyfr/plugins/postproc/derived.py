from functools import cached_property
import re

import numpy as np

from pyfr.fieldexprs import FieldExprs
from pyfr.plugins.postproc.base import BasePostProcPlugin
from pyfr.stats import AlgebraicEvaluator, soln_exprs
from pyfr.stats.provider import deriv_fields


class TableDerivedPostProc(BasePostProcPlugin):
    systems = '.*'
    dimensions = '2|3'
    export_types = '.*'

    def __init__(self, name, source, cfg, export_type=None, kind=None,
                 want=None):
        self.name = name

        super().__init__(source, cfg, export_type, kind, want)

        self.elementscls = source.elementscls
        self.derived, self.support = soln_exprs(self.elementscls, source.ndims,
                                                cfg, [name])

        # Restrict the outputs to any requested subset
        if want is not None:
            self.derived = {n: e for n, e in self.derived.items()
                            if n in want}

        self.fields = {n: [n] for n in self.derived}
        self._eval = AlgebraicEvaluator(self.derived, self.support)
        fexprs = FieldExprs(self.elementscls, source.ndims, cfg)
        self._state = fexprs.state_fields(self._eval.vars)

        # Quantities whose derivatives the expressions reference
        self.grad_fields, self.lap_fields = deriv_fields(self._exprs)

        # Quantities using surface geometry are boundary-export only
        if self._on_boundary and kind != 'boundary':
            raise RuntimeError(f'Postproc {name} is only available for '
                               'boundary exports')

    @property
    def _exprs(self):
        return (*self.derived.values(), *self.support.values())

    @property
    def _on_boundary(self):
        return any(re.search(r'\b(norm_[xyz]|boundary_dist)\b', e)
                   for e in self._exprs)

    @cached_property
    def _pnames(self):
        privars = self.elementscls.privars(self.ndims, self.cfg)
        words = {w for e in self._exprs for w in re.findall(r'\w+', e)}
        gpat = rf'grad_({'|'.join(privars)})_[xyz]'
        grads = sorted(w for w in words if re.fullmatch(gpat, w))

        return [v for v in privars if v in words] + grads

    def _process(self, data):
        # Gradient symbols reference the primitive variable gradients
        ns = {v: data[v] for v in self._pnames}

        # Supply the state quantities which the expressions depend on
        ns |= self._state(data)

        # Surface geometry symbols on boundary exports
        if self._on_boundary:
            ns |= dict(zip(('norm_x', 'norm_y', 'norm_z'), data.normals))
            ns['boundary_dist'] = data.boundary_dist

        out = self._eval(ns)

        # Broadcast any constant-valued quantities over the points
        shape = data.ploc.shape[:-1]
        for n, v in out.items():
            if np.shape(v) != shape:
                out[n] = np.full(shape, v)

        data.fields |= out
