from collections import defaultdict
from functools import cached_property
import re

import numpy as np

from pyfr.fields import FieldRecovery
from pyfr.mpiutil import first_coll, get_comm_rank_root
from pyfr.plugins.postproc.adapters import BoundaryPostProcData, PostProcData
from pyfr.plugins.postproc.base import BasePostProcPlugin
from pyfr.plugins.postproc.source import BaseDataSource
from pyfr.stats import AlgebraicEvaluator, tavg_exprs
from pyfr.stats.provider import deriv_fields, name_tokens


class TavgDataMixin:
    def __init__(self, source, pvars, ploc, *args):
        self.texprs = source.texprs

        # Keep the fields under their original names
        self._stored = pvars

        super().__init__(source, self._pvars(), ploc, *args)

    @cached_property
    def porder(self):
        return self.cfg.getint('solver', 'order')

    @property
    def aliases(self):
        return self.texprs.aliases

    def _pvars(self):
        # Expose each field under its name without the average prefix
        pvars = {n.removeprefix('avg-'): v for n, v in self._stored.items()}

        # Deduplicated moments resolve through their alias
        pvars |= {c: pvars[s] for c, s in self.aliases.items()}

        # Primitive (or grad_X_Y) name -> index in soln.fields for tavg
        for name, expr in self.texprs.avgs.items():
            if (var := expr.strip('() \t')).isidentifier():
                pvars.setdefault(var, pvars[name])

        return pvars

    def avg(self, name):
        # Resolve canonical moment names through the alias map
        name = self.aliases.get(name, name)

        return self._stored[f'avg-{name}']

    def grad_avg(self, name):
        # Gradient components are stacked contiguously per field
        name = self.aliases.get(name, name)
        dims = 'xyz'[:self.ndims]

        return [self._stored[f'grad_{name}_{x}'] for x in dims]

    def lap_avg(self, name):
        name = self.aliases.get(name, name)

        return self._stored[f'lap_{name}']

    def __getitem__(self, name):
        # Gradients of the mean fields stand in for those of the primitives
        if m := re.fullmatch(r'grad_(\w+?)_([xyz])', name):
            return self.grad_avg(m[1])['xyz'.index(m[2])]
        elif m := re.fullmatch(r'lap_(\w+)', name):
            return self.lap_avg(m[1])
        elif m := re.fullmatch(r'norm_([xyz])', name):
            return self.normals['xyz'.index(m[1])]
        elif name in ('grid_hmin', 'grid_hmax'):
            return self._stored[name]
        elif name == 'porder':
            return self.porder
        elif name == 'boundary_dist':
            return self.boundary_dist
        else:
            # Mean fields stand in for the primitives at export time
            try:
                return self.avg(name)
            except KeyError:
                raise RuntimeError(f'Postproc on averages requires avg-{name}')


class TavgPostProcData(TavgDataMixin, PostProcData):
    pass


class TavgBoundaryPostProcData(TavgDataMixin, BoundaryPostProcData):
    pass


class StatsFinalisePostProc(BasePostProcPlugin):
    name = 'stats'
    export_types = '.*'
    source_prefix = 'tavg'

    def __init__(self, source, cfg, export_type=None, kind=None, want=None):
        super().__init__(source, cfg, export_type, kind, want)

        # Derive the output expressions from the configuration
        te = source.texprs
        self.hidden = te.hidden
        self.derived = dict(te.derived)

        # Quantities needing surface geometry, directly or transitively
        bpat = r'\b(norm_[xyz]|boundary_dist)\b'
        onb = {}
        for n, e in {**self.hidden, **self.derived}.items():
            deps = any(map(onb.get, name_tokens(e)))
            onb[n] = bool(re.search(bpat, e)) or deps
        self.boundary_only = {n for n, b in onb.items() if b}

        # Boundary-only quantities are unavailable off a boundary export
        if kind != 'boundary':
            self.derived = {n: e for n, e in self.derived.items()
                            if n not in self.boundary_only}

        # Restrict to the requested outputs plus their dependencies
        if want is not None:
            keep = self._dep_closure(want)
            self.derived = {n: e for n, e in self.derived.items()
                            if n in keep}
            self.fields = {n: [n] for n in self.derived if n in want}
        else:
            self.fields = {n: [n] for n in self.derived}

        # Quantities whose derivatives the outputs reference
        self.grad_fields, self.lap_fields = deriv_fields(self.derived.values())

        # Select the hidden quantities whose derivatives are referenced
        dnames = self.grad_fields | self.lap_fields
        hidden = {n: e for n, e in self.hidden.items() if n in dnames}

        self._eval_hidden = AlgebraicEvaluator(hidden, compound=te.avgs)
        self._eval_derived = AlgebraicEvaluator(self.derived, self.hidden)

    def _dep_closure(self, want):
        # Close the requested names over their expression dependencies
        keep = {n for n in self.derived if n in want}
        pending = list(keep)
        while pending:
            for tok in name_tokens(self.derived.get(pending.pop(), '')):
                if tok in self.derived and tok not in keep:
                    keep.add(tok)
                    pending.append(tok)

        return keep

    @property
    def needs_gridh(self):
        return any(re.search(r'\bgrid_h', e) for e in self.derived.values())

    def derived_fields(self, fields):
        subs = {n.removeprefix('avg-'): v for n, v in fields.items()
                if n.startswith('avg-')}

        return self._eval_hidden(subs)

    def _process(self, data):
        ev = self._eval_derived
        data.fields |= ev({n: data[n] for n in ev.vars})


class TavgDataSource(BaseDataSource):
    prefix = 'tavg'
    adapters = {'volume': TavgPostProcData,
                'boundary': TavgBoundaryPostProcData}

    @property
    def cfgsect(self):
        return self.stats.get('tavg', 'cfg-section')

    @property
    def cache_key(self):
        return (*super().cache_key, self.cfgsect)

    @cached_property
    def texprs(self):
        # Re-derive the expression lists from the stored configuration
        return tavg_exprs(self.cfg, self.cfgsect, self.ndims, self.elementscls)

    def pvar_names(self, data_fields, groups):
        return list(data_fields)

    def to_pvars(self, block, groups):
        return block.astype(float)

    def _diff_fields(self, soln, dset, pp_plugins):
        comm, rank, root = get_comm_rank_root()

        # Select the stored fields whose derivatives are referenced
        names = [f.removeprefix('avg-') for f in soln.fields]
        sidxs = [i for i, n in enumerate(names) if n in dset]

        # Augment each element type with plugin-derived nodal fields
        derived, dmap = None, {}
        for et, d in soln.data.items():
            fmap = dict(zip(soln.fields, d.swapaxes(0, 1)))
            dv = {n: v for pp in pp_plugins
                  for n, v in pp.derived_fields(fmap).items()}
            derived = list(dv)

            # Differentiate the stored and derived fields together
            flds = [d[:, i] for i in sidxs] + [*dv.values()]
            if flds:
                dmap[et] = np.stack(flds, axis=1)

        # Names of the derived fields, from any rank holding elements
        derived = first_coll(comm, derived, [])

        return [names[i] for i in sidxs] + derived, dmap

    def _mean_state_vars(self, soln, dset):
        # Locate the mean primitives for boundary state corrections
        privars = self.elementscls.privars(self.ndims, self.cfg)
        stored = all(f'avg-{v}' in soln.fields for v in privars)
        if stored and dset.intersection(privars):
            return privars
        else:
            return []

    def _deriv_fields(self, rec, soln, pp_plugins, gset, lset):
        # Differentiate the whole mean state if any of it is referenced
        pvars = self._mean_state_vars(soln, gset | lset)
        dset = gset | lset | set(pvars)
        names, dmap = self._diff_fields(soln, dset, pp_plugins)
        vidxs = [names.index(v) for v in pvars]
        gidxs = [i for i, n in enumerate(names) if n in gset]
        lidxs = [i for i, n in enumerate(names) if n in lset]
        derivs = defaultdict(list)

        # Differentiate the fields and keep the requested derivatives
        if names:
            gmap = rec.grad_corrected(dmap, vidxs)
            for et, g in gmap.items():
                derivs[et].append(g[:, gidxs].reshape(len(g), -1, g.shape[-1]))
        if lidxs:
            lgmap = {et: g[:, lidxs] for et, g in gmap.items()}
            for et, lap in rec.laplacian_of(lgmap).items():
                derivs[et].append(lap)

        # Name the derivatives in the order they are held
        dims = 'xyz'[:self.ndims]
        dnames = [*(f'grad_{names[i]}_{x}' for i in gidxs for x in dims),
                  *(f'lap_{names[i]}' for i in lidxs)]

        return dnames, derivs

    def prepare(self, mesh, soln, pp_plugins):
        super().prepare(mesh, soln, pp_plugins)

        # Augment averaged data with derived fields, gradients and Laplacians
        aliases = self.texprs.aliases
        gridh = any(pp.needs_gridh for pp in pp_plugins)

        # Quantities whose gradients and Laplacians the plugins reference
        gset = {aliases.get(f, f) for pp in pp_plugins
                for f in pp.grad_fields}
        lset = {aliases.get(f, f) for pp in pp_plugins
                for f in pp.lap_fields}

        if not gset and not lset and not gridh:
            return []

        # Require a solution of at least second order
        if self.cfg.getint('solver', 'order') < 2:
            raise ValueError('Statistics field expansion requires a solution '
                             'of order >= 2')

        # Averaged data lacks stored gradients; compute them on demand
        rec = FieldRecovery(mesh, self.cfg)

        # Corrected gradients and the associated stabilised Laplacians
        dnames, derivs = self._deriv_fields(rec, soln, pp_plugins, gset, lset)

        for et, d in soln.data.items():
            stack = [d, *derivs[et]]
            if gridh:
                stack.append(rec.grid_spacing(et))

            soln.data[et] = np.concatenate(stack, axis=1)

        # Name the fields in the order they appear in the augmented data
        data_fields = [*soln.fields, *dnames]
        if gridh:
            data_fields += ['grid_hmin', 'grid_hmax']

        soln.data_fields = data_fields

        # Return the names of the additional fields
        return data_fields[len(soln.fields):]
