import numpy as np

from pyfr.exprs import npeval
from pyfr.solvers.baseadvecdiff import (BaseAdvectionDiffusionBCInters,
                                        BaseAdvectionDiffusionIntInters,
                                        BaseAdvectionDiffusionMPIInters)
from pyfr.solvers.euler.inters import (MassFlowBCMixin, NIRFBCMixin,
                                       PressureBCMixin)


class TplargsMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        rsolver = self.cfg.get('solver-interfaces', 'riemann-solver')
        visc_corr = self.cfg.get('solver', 'viscosity-correction', 'none')
        self.p_min = self.cfg.getfloat('solver-interfaces', 'p-min',
                                       5*self._be.fpdtype_eps)

        self._tplargs = dict(ndims=self.ndims, nvars=self.nvars,
                             rsolver=rsolver, visc_corr=visc_corr,
                             c=self.c, p_min=self.p_min)

        # Pass the viscosity as a kernel argument
        self.set_external('mu', 'scalar fpdtype_t', value=self.c['mu'])


class NavierStokesIntInters(TplargsMixin,
                            BaseAdvectionDiffusionIntInters):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._tplargs['rperiodic'] = self._rperiodic

        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.intconu')
        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.intcflux')

        self.kernels['con_u'] = lambda: self._be.kernel(
            'intconu', tplargs=self._tplargs, dims=[self.ninterfpts],
            ulin=self.scal_lhs, urin=self.scal_rhs,
            ulout=self._comm_lhs, urout=self._comm_rhs, rmat=self._rotmat
        )
        def comm_flux():
            sc = self.shock_capturing
            return self._be.kernel(
                'intcflux', tplargs=self._tplargs | sc.tplargs,
                dims=[self.ninterfpts], extrns=self._external_args,
                ul=self.scal_lhs, ur=self.scal_rhs,
                gradul=self._vect_lhs, gradur=self._vect_rhs,
                nl=self._pnorm_lhs, rmat=self._rotmat,
                **self._external_vals, **sc.comm_flux_args(self)
            )

        self.kernels['comm_flux'] = comm_flux


class NavierStokesMPIInters(TplargsMixin,
                            BaseAdvectionDiffusionMPIInters):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.mpiconu')
        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.mpicflux')

        # Our side of the common solution jump is zero if β = -0.5
        if self.c['ldg-beta'] != -0.5:
            self.kernels['con_u'] = lambda: self._be.kernel(
                'mpiconu', tplargs=self._tplargs, dims=[self.ninterfpts],
                ulin=self.scal_lhs, urin=self.scal_rhs, ulout=self._comm_lhs
            )
        def comm_flux():
            sc = self.shock_capturing
            return self._be.kernel(
                'mpicflux', tplargs=self._tplargs | sc.tplargs,
                dims=[self.ninterfpts], extrns=self._external_args,
                ul=self.scal_lhs, ur=self.scal_rhs,
                gradul=self._vect_lhs, gradur=self._vect_rhs,
                nl=self._pnorm_lhs, **self._external_vals,
                **sc.comm_flux_args(self)
            )

        self.kernels['comm_flux'] = comm_flux


class NavierStokesBaseBCInters(TplargsMixin, BaseAdvectionDiffusionBCInters):
    cflux_state = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Additional BC specific template arguments
        self._tplargs['bctype'] = self.type
        self._tplargs['bccfluxstate'] = self.cflux_state

        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.bcconu')
        self._be.pointwise.register('pyfr.solvers.navstokes.kernels.bccflux')

        self.kernels['con_u'] = lambda: self._be.kernel(
            'bcconu', tplargs=self._tplargs, dims=[self.ninterfpts],
            extrns=self._external_args, ulin=self.scal_lhs,
            ulout=self._comm_lhs, nlin=self._pnorm_lhs,
            **self._external_vals
        )
        def comm_flux():
            sc = self.shock_capturing
            return self._be.kernel(
                'bccflux', tplargs=self._tplargs | sc.tplargs,
                dims=[self.ninterfpts], extrns=self._external_args,
                ul=self.scal_lhs, gradul=self._vect_lhs, nl=self._pnorm_lhs,
                **self._external_vals, **sc.comm_flux_args(self)
            )

        self.kernels['comm_flux'] = comm_flux

    def comm_entropy_kernel(self, entmin_lhs):
        # Physics-specific callback for entropy filtering
        self._be.pointwise.register(
            'pyfr.solvers.navstokes.kernels.bccent'
        )

        return lambda: self._be.kernel(
            'bccent', tplargs=self._tplargs, dims=[self.ninterfpts],
            extrns=self._external_args, entmin_lhs=entmin_lhs,
            nl=self._pnorm_lhs, ul=self.scal_lhs, **self._external_vals
        )


class NavierStokesNoSlpWallBCInters(NavierStokesBaseBCInters):
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        # Walls take no penalty on the jump to their Riemann state
        self.c['ldg-tau'] = 0.0

        # Correction of the normal gradient at the wall for a unit jump
        gcorr = self._const_mat(lhs, 'get_gcorr_for_inters')
        self.set_external('gcorr', 'in fpdtype_t', value=gcorr)


class NavierStokesNoSlpIsotWallBCInters(NavierStokesNoSlpWallBCInters):
    type = 'no-slp-isot-wall'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        self.c['cpTw'], = self._eval_opts(['cpTw'])
        self.c |= self._exp_opts('uvw'[:self.ndims],
                                 default={'u': 0, 'v': 0, 'w': 0})

    @classmethod
    def common_consts(cls, cfg, cfgsect, ndims):
        # Mirrors bc_ldg_state in no-slp-isot-wall.mako
        consts = cfg.items_as('constants', float)

        c = {'gamma': consts['gamma'],
             'cpTw': npeval(cfg.getexpr(cfgsect, 'cpTw'), consts)}
        for v in 'uvw'[:ndims]:
            c[v] = npeval(cfg.getexpr(cfgsect, v, '0'), consts)

        return c

    @staticmethod
    def common_pri_state(pl, nl, c):
        rho = pl[0]
        uw = [np.full_like(rho, c[v]) for v in 'uvw'[:len(pl) - 2]]
        p = (c['gamma'] - 1)/c['gamma']*c['cpTw']*rho

        return [rho, *uw, p]


class NavierStokesNoSlpAdiaWallBCInters(NavierStokesNoSlpWallBCInters):
    type = 'no-slp-adia-wall'

    @staticmethod
    def common_pri_state(pl, nl, c):
        # No-slip wall: zero velocity, as bc_ldg_state in the mako
        return [pl[0], *(np.zeros_like(v) for v in pl[1:-1]), pl[-1]]


class NavierStokesSlpAdiaWallBCInters(NavierStokesBaseBCInters):
    type = 'slp-adia-wall'
    cflux_state = None

    @staticmethod
    def common_pri_state(pl, nl, c):
        # Slip wall: remove the normal velocity, as bc_ldg_state in the mako
        vel = np.asarray(pl[1:-1])
        un = np.linalg.vecdot(vel, nl, axis=0)

        return [pl[0], *(vel - un*nl), pl[-1]]


class NavierStokesCharRiemInvBCInters(NavierStokesBaseBCInters):
    type = 'char-riem-inv'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        self.c |= self._exp_opts(['rho', 'p', 'u', 'v', 'w'][:self.ndims + 2])


class NavierStokesSupInflowBCInters(NavierStokesBaseBCInters):
    type = 'sup-in-fa'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        self.c |= self._exp_opts(['rho', 'p', 'u', 'v', 'w'][:self.ndims + 2])


class NavierStokesSupOutflowBCInters(NavierStokesBaseBCInters):
    type = 'sup-out-fn'
    cflux_state = 'ghost'


class NavierStokesSubInflowFrvBCInters(NavierStokesBaseBCInters):
    type = 'sub-in-frv'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        self.c |= self._exp_opts(
            ['rho', 'u', 'v', 'w'][:self.ndims + 1],
            default={'u': 0, 'v': 0, 'w': 0}
        )


class NavierStokesSubInflowFtpttangBCInters(NavierStokesBaseBCInters):
    type = 'sub-in-ftpttang'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        gamma = self.cfg.getfloat('constants', 'gamma')

        # Pass boundary constants to the backend
        self.c['cpTt'], = self._eval_opts(['cpTt'])
        self.c |= self._exp_opts(['pt'])
        self.c['Rdcp'] = (gamma - 1.0)/gamma

        # Calculate u, v velocity components from the inflow angle
        theta = self._eval_opts(['theta'])[0]*np.pi/180.0
        velcomps = np.array([np.cos(theta), np.sin(theta), 1.0])

        # Adjust u, v and calculate w velocity components for 3-D
        if self.ndims == 3:
            phi = self._eval_opts(['phi'])[0]*np.pi/180.0
            velcomps[:2] *= np.sin(phi)
            velcomps[2] *= np.cos(phi)

        self.c['vc'] = velcomps[:self.ndims]


class NavierStokesSubOutflowBCInters(NavierStokesBaseBCInters):
    type = 'sub-out-fp'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)

        self.c |= self._exp_opts(['p'])


class NavierStokesCharRiemInvMassFlowBCInters(MassFlowBCMixin,
                                              NavierStokesBaseBCInters):
    type = 'char-riem-inv-mass-flow'
    cflux_state = 'ghost'


class NavierStokesCharRiemInvPressureBCInters(PressureBCMixin,
                                              NavierStokesBaseBCInters):
    type = 'char-riem-inv-pressure'
    cflux_state = 'ghost'


class NavierStokesCharRiemInvNIRFBCInters(NIRFBCMixin,
                                          NavierStokesBaseBCInters):
    type = 'char-riem-inv-nirf'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)
        self.c |= self._exp_opts(
            ['rho', 'p', 'u', 'v', 'w'][:self.ndims + 2], lhs
        )


class NavierStokesNoSlpAdiaWallNIRFBCInters(NIRFBCMixin,
                                            NavierStokesBaseBCInters):
    type = 'no-slp-adia-wall-nirf'
    cflux_state = 'ghost-imperm'


class NavierStokesSlpAdiaWallNIRFBCInters(NIRFBCMixin,
                                          NavierStokesBaseBCInters):
    type = 'slp-adia-wall-nirf'


class NavierStokesSupInflowNIRFBCInters(NIRFBCMixin,
                                        NavierStokesBaseBCInters):
    type = 'sup-in-fa-nirf'
    cflux_state = 'ghost'

    def __init__(self, be, lhs, elemap, cfgsect, cfg, bccomm):
        super().__init__(be, lhs, elemap, cfgsect, cfg, bccomm)
        self.c |= self._exp_opts(
            ['rho', 'p', 'u', 'v', 'w'][:self.ndims + 2], lhs
        )
