from pyfr.exprs import syms, tangent
from pyfr.solvers.baseadvecdiff import BaseAdvectionDiffusionElements
from pyfr.solvers.euler.elements import BaseFluidElements
from pyfr.solvers.navstokes.transport import Transport


class NavierStokesElements(BaseFluidElements, BaseAdvectionDiffusionElements):
    # Use the pressure and density fields for shock sensing
    shockvars = ('p', 'rho')

    @classmethod
    def stats_tables(cls, cfg):
        return super().stats_tables(cfg) + ['pyfr.solvers.navstokes']

    @classmethod
    def auxvars(cls, ndims, cfg):
        return super().auxvars(ndims, cfg) | {'nu': 'mu/rho'}

    @classmethod
    def externs(cls, cfg):
        c = cfg.items_as('constants', float)

        # Pass the constants the transport properties ask for as arguments
        return super().externs(cfg) | {k: c[k] for k in Transport.externs}

    @classmethod
    def state(cls, cfg, externs={}):
        trans = Transport(cfg, cls.eos(cfg, externs), externs)
        props = {'mu': trans.viscosity, 'kappa': trans.conductivity}

        return super().state(cfg, externs) | props

    @classmethod
    def macros(cls, ndims, cfg):
        eos = cls.eos(cfg, {k: syms(k) for k in cls.externs(cfg)})
        state, dstate = [syms('rho'), syms('e')], [syms('drho'), syms('de')]

        # Differentiate cp*T given the density and internal energy
        dcpT = tangent(lambda s: eos.cpT_re(*s), state, dstate)

        # Obtain the internal energy from the density and cp*T
        rho, cpT = syms('rho'), syms('cpT')
        rhoe = eos.rhoe_rp(rho, eos.pressure_rT(rho, cpT))

        # Differentiate the internal energy along the density at a fixed cp*T
        rhoe_rT = lambda s: eos.rhoe_rp(s[0], eos.pressure_rT(*s))
        drhoe = tangent(rhoe_rT, [state[0], eos.cpT_re(*state)], [1.0, 0.0])

        return super().macros(ndims, cfg) | {
            'diff_cpT': ('rho, e, drho, de', {'cpT': dcpT}),
            'rhoe_rT': ('rho, cpT', {'rhoe': rhoe}),
            'drhoe_drho': ('rho, e', {'drhoe': drhoe})
        }

    def set_backend(self, *args, **kwargs):
        super().set_backend(*args, **kwargs)

        # Can elide interior flux calculations at p = 0
        if self.shape.order == 0:
            return

        # Register our flux kernels
        kprefix = 'pyfr.solvers.navstokes.kernels'
        self._be.pointwise.register(f'{kprefix}.tflux')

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
        if self.grad_fusion:
            pts, fused = 'upts', True
            kname = 'disf_fused'
        elif self.fluxaa:
            pts, fused = 'qpts', False
            kname = 'disf'
        else:
            pts, fused = 'upts', False
            kname = 'disf'

        npts = self.nqpts if pts == 'qpts' else self.nupts
        has_uin = pts == 'upts'

        # Build per-region kernel args
        disf = []
        for rgn in ('curved', 'linear'):
            if rgn not in r:
                continue

            # Region-specific geometry kwargs
            fkt, kw = self.flux_metrics(rgn, pts)
            ktype = f'{fkt}-fused' if fused else fkt

            if has_uin:
                kw['f'] = s(self._vect_upts, rgn)
                if fused:
                    kw['gradu'] = s(self._grad_upts, rgn)

                    # Take the gradients to physical space within the kernel
                    kw |= self.grad_metrics(rgn)[1]
            else:
                kw['f'] = s(self._vect_qpts, rgn)

            disf.append((ktype, r[rgn], rgn, kw))

        def disf_k(u):
            sc = self.shock_capturing
            return self._make_sliced_kernel(
                self._be.kernel(
                    'tflux', tplargs=tplargs | sc.tplargs | {'ktype': kt},
                    dims=[npts, n], u=s(u, rgn), defs=self.defs, **kw,
                    **sc.flux_args(self, rgn, pts)
                )
                for kt, n, rgn, kw in disf
            )

        # Take the solution from the bank or the quadrature points
        if has_uin:
            self.kernels[kname] = lambda uin: disf_k(self.scal_upts[uin])
        else:
            self.kernels[kname] = lambda: disf_k(self._scal_qpts)
