import numpy as np

from pyfr.exprs import Tangent, syms, tangent
from pyfr.solvers.base.elements import ExportableField
from pyfr.solvers.baseadvec import BaseAdvectionElements
from pyfr.solvers.euler.eos import IdealGas


class BaseFluidElements:
    @staticmethod
    def privars(ndims, cfg):
        if ndims == 2:
            return ['rho', 'u', 'v', 'p']
        elif ndims == 3:
            return ['rho', 'u', 'v', 'w', 'p']

    @staticmethod
    def convars(ndims, cfg):
        if ndims == 2:
            return ['rho', 'rhou', 'rhov', 'E']
        elif ndims == 3:
            return ['rho', 'rhou', 'rhov', 'rhow', 'E']

    @staticmethod
    def visvars(ndims, cfg):
        if ndims == 2:
            return {
                'density': ['rho'],
                'velocity': ['u', 'v'],
                'pressure': ['p']
            }
        elif ndims == 3:
            return {
                'density': ['rho'],
                'velocity': ['u', 'v', 'w'],
                'pressure': ['p']
            }

    @staticmethod
    def auxvars(ndims, cfg):
        c, aux = cfg.items_as('constants', float), {}

        # Temperatures are normalised by the wall state cp*Tw
        if 'cpTw' in c:
            aux['T'] = f'cpT/{c['cpTw']}'
            aux['T0'] = f'cpT0/{c['cpTw']}'

            for x in 'xyz'[:ndims]:
                aux[f'grad_T_{x}'] = f'grad_cpT_{x}/{c['cpTw']}'

        return aux

    @staticmethod
    def eos(cfg, externs={}):
        return IdealGas(cfg.items_as('constants', float) | externs)

    @staticmethod
    def externs(cfg):
        c = cfg.items_as('constants', float)

        # Pass the constants the equation of state asks for as arguments
        return {k: c[k] for k in IdealGas.externs}

    @classmethod
    def pri_to_con(cls, ndims, cfg):
        return cls.eos(cfg).pri_to_con

    @classmethod
    def con_to_pri(cls, ndims, cfg):
        return cls.eos(cfg).con_to_pri

    @classmethod
    def diff_con_to_pri(cls, ndims, cfg):
        nvars = len(cls.convars(ndims, cfg))

        return Tangent(cls.eos(cfg).con_to_pri, nvars)

    @classmethod
    def con_is_admissible(cls, ndims, cfg):
        return cls.eos(cfg).con_is_admissible

    @classmethod
    def state(cls, cfg, externs={}):
        eos = cls.eos(cfg, externs)

        return {
            'csnd': eos.sound_speed, 'bulk': eos.bulk_modulus,
            'gruneisen': eos.gruneisen, 'cpT': eos.cpT, 'mach': eos.mach,
            'p0': eos.p0, 'cpT0': eos.cpT0
        }

    @classmethod
    def macros(cls, ndims, cfg):
        privars, nvars = cls.privars(ndims, cfg), len(cls.convars(ndims, cfg))
        cons, grad_cons = syms('cons', nvars), syms('grad_cons', ndims, nvars)

        # Refer to the constants which kernels take as arguments by name
        externs = {k: syms(k) for k in cls.externs(cfg)}
        eos, fns = cls.eos(cfg, externs), cls.state(cfg, externs)

        def state(cons):
            pris = eos.con_to_pri(cons)
            derived = {k: fn(pris) for k, fn in fns.items()}

            return {'pri': pris} | dict(zip(privars, pris)) | derived

        # Differentiate along each direction in turn
        dirs = [tangent(state, cons, g) for g in grad_cons]
        grads = {k: np.array([d[k] for d in dirs]).T for k in dirs[0]}

        # Obtain the internal energy from the density and pressure
        rhoe = eos.rhoe_rp(syms('rho'), syms('p'))

        # Obtain the entropy and the quantities which must remain positive
        pris = eos.con_to_pri(cons)
        d, pth = eos.positives(pris)
        bounds = {'d': d, 'pth': pth, 's': eos.entropy(pris)}

        # Obtain the second of them from the density and entropy
        rho, s = syms('rho'), syms('s')
        pth_rs = eos.positives([rho, eos.pressure_rs(rho, s)])[1]

        return {
            'state': ('cons', state(cons)),
            'grad_state': ('cons, grad_cons', grads),
            'rhoe_rp': ('rho, p', {'rhoe': rhoe}),
            'entropy': ('cons', bounds),
            'pth_rs': ('rho, s', {'pth': pth_rs})
        }

    @staticmethod
    def stats_tables(cfg):
        return ['pyfr.solvers.euler']

    @classmethod
    def tags(cls, ndims, cfg):
        return super().tags(ndims, cfg) | {'eos': cls.eos(cfg).name}

    @classmethod
    def eos_tplargs(cls, ndims, cfg):
        return {
            'ndims': ndims,
            'nvars': len(cls.convars(ndims, cfg)),
            'c': cfg.items_as('constants', float),
        }

    def set_backend(self, *args, **kwargs):
        super().set_backend(*args, **kwargs)

        # Register wavespeed kernel for CFL-based time stepping
        self._be.pointwise.register('pyfr.solvers.euler.kernels.wavespeed')

    def init_wavespeed(self):
        self._wspd = self._be.matrix((1, self.neles), tags={'align'})
        self.kernels['wavespeed'] = lambda uin: self._wavespeed_kernel(uin)

        def cfl_getter():
            with np.errstate(divide='ignore'):
                wspd = (2*self.shape.order + 1)*self._wspd.get()[0]
                return np.nan_to_num(1/wspd, posinf=0.0)

        self.export_fields.append(ExportableField(
            name='dt-cfl', shape=(), getter=cfl_getter
        ))
        return self._wspd

    def _wavespeed_kernel(self, uin):
        r, s = self.mesh_regions, self._slice_mat

        tplargs = {
            'ndims': self.ndims,
            'nvars': self.nvars,
            'nverts': len(self.shape.linspts),
            'c': self.cfg.items_as('constants', float),
            'jac_exprs': self.shape.jac_exprs
        }

        wkerns = []
        for rgn in ('curved', 'linear'):
            if rgn not in r:
                continue

            if rgn == 'curved':
                kw = {'smats': self.curved_smat_at('upts'),
                      'rcpdjac': self.rcpdjac_at('upts', 'curved')}
            else:
                kw = {'verts': self.centred_ploc_at('linspts', 'linear'),
                      'upts': self.upts}

            wkerns.append(self._be.kernel(
                'wavespeed', tplargs=tplargs | {'ktype': rgn},
                dims=[self.nupts, r[rgn]], u=s(self.scal_upts[uin], rgn),
                wspd=s(self._wspd, rgn), defs=self.defs, **kw
            ))

        if len(wkerns) > 1:
            return self._be.unordered_meta_kernel(wkerns)
        else:
            return wkerns[0]


class EulerElements(BaseFluidElements, BaseAdvectionElements):
    def set_backend(self, *args, **kwargs):
        super().set_backend(*args, **kwargs)

        # Can elide interior flux calculations at p = 0
        if self.shape.order == 0:
            return

        # Register our flux kernels
        self._be.pointwise.register('pyfr.solvers.euler.kernels.tflux')

        # Template parameters for the flux kernels
        tplargs = {
            'ndims': self.ndims,
            'nvars': self.nvars,
            'nverts': len(self.shape.linspts),
            'c': self.cfg.items_as('constants', float),
            'jac_exprs': self.shape.jac_exprs
        }

        # Helpers
        r, s = self.mesh_regions, self._slice_mat

        # Mode-dependent setup
        pts = 'qpts' if self.fluxaa else 'upts'
        npts = self.nqpts if pts == 'qpts' else self.nupts
        has_uin = pts == 'upts'

        # Build per-region kernel args
        disf = []
        for rgn in ('curved', 'linear'):
            if rgn not in r:
                continue

            # Region-specific geometry kwargs
            fkt, kw = self.flux_metrics(rgn, pts)

            if has_uin:
                kw['f'] = s(self._vect_upts, rgn)
            else:
                kw['f'] = s(self._vect_qpts, rgn)

            disf.append((r[rgn], rgn, fkt, kw))

        def disf_k(u):
            sc = self.shock_capturing
            return self._make_sliced_kernel(
                self._be.kernel(
                    'tflux', tplargs=tplargs | sc.tplargs | {'ktype': fkt},
                    dims=[npts, n], u=s(u, rgn), defs=self.defs, **kw,
                    **sc.flux_args(self, rgn, pts)
                )
                for n, rgn, fkt, kw in disf
            )

        # Take the solution from the bank or the quadrature points
        if has_uin:
            self.kernels['disf'] = lambda uin: disf_k(self.scal_upts[uin])
        else:
            self.kernels['disf'] = lambda: disf_k(self._scal_qpts)
