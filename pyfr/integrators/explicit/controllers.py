from pyfr.integrators.base import StepInfo
from pyfr.integrators.controllers import CFLControllerMixin, PIControllerMixin
from pyfr.integrators.explicit.base import BaseExplicitIntegrator


class BaseExplicitController(BaseExplicitIntegrator):
    # Maximum allowed time step
    dtmax = float('inf')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Stats on the most recent step
        self.stepinfo = []

        # Start the plugins and, if not restarting, fire off any event handlers
        self._start_plugins()

    def advance_to(self, t):
        if t < self.tcurr:
            raise ValueError('Advance time is in the past')

        while self.tcurr < t and self.tcurr < self.tend:
            # Decide on the time step
            dt = self._next_dt(t)

            # Take the step
            idxcurr, wtime = self._timed_step(self.tcurr, dt)

            # We are not adaptive, so accept every step
            self._accept_step(dt, idxcurr, wtime)

    def _next_dt(self, t):
        return self._clamp_dt(min(self.dt, self.dtmax), t)

    def _accept_step(self, dt, idxcurr, wtime, err=None):
        self._advance_time(dt)
        self.nacptsteps += 1
        self.stepinfo.append(StepInfo(dt, 'accept', err, wtime))

        self.idxcurr = idxcurr

        self._invalidate_caches()

        # Run any plugins
        self._run_plugins()

        # Clear the step info
        self.stepinfo = []

    def _reject_step(self, dt, idxold, wtime, err=None):
        if dt <= self.dtmin:
            raise RuntimeError('Minimum sized time step rejected')

        self.nrjctsteps += 1
        self.stepinfo.append(StepInfo(dt, 'reject', err, wtime))

        self.idxcurr = idxold

        # Pre-process the retained solution
        self.system.preproc(self.tcurr, idxold)


class ExplicitNoneController(BaseExplicitController):
    controller_name = 'none'
    controller_has_variable_dt = False
    controller_needs_errest = False
    controller_needs_cfl = False


class ExplicitCFLController(CFLControllerMixin, BaseExplicitController):
    pass


class ExplicitPIController(PIControllerMixin, BaseExplicitController):
    def __init__(self, backend, systemcls, mesh, initsoln, cfg):
        super().__init__(backend, systemcls, mesh, initsoln, cfg)

        self._init_pi_controller(initsoln)

    def advance_to(self, t):
        if t < self.tcurr:
            raise ValueError('Advance time is in the past')

        # Constants
        maxf = self._maxfac
        minf = self._minfac
        saff = self._saffac
        sord = self.stepper_order

        expa = self._pi_alpha / sord
        expb = self._pi_beta / sord

        while self.tcurr < t and self.tcurr < self.tend:
            # Decide on the time step
            dt = self._clamp_dt(min(self.dt, self._dtlim, self.dtmax), t)

            # Take the step
            (icurr, iprev, ierr), wtime = self._timed_step(self.tcurr, dt)

            # Estimate the error
            err = self._errest(icurr, ierr)

            # Determine time step adjustment factor
            fac = err**-expa * self._errprev**expb
            fac = min(maxf, max(minf, saff*fac))

            # Compute the size of the next step
            self.dt = fac*dt

            # Decide if to accept or reject the step
            if err < 1.0:
                self._errprev = err
                self._accept_step(dt, icurr, wtime, err=err)
            else:
                self._reject_step(dt, iprev, wtime, err=err)

            # Update the learned stability limit from this step
            if self._auto_dtmax:
                self._update_dtlim(dt, err < 1.0)
