import math

import numpy as np

from pyfr.dsl import BaseCodeGenerator, Simplifier, parse_expr
from pyfr.dsl.derivs import Differentiator
from pyfr.dsl.nodes import Float, Int, Var, walk_expr
from pyfr.dsl.rewriter import rename_vars
from pyfr.exprs import NPEvalCodeGenerator, npeval
from pyfr.mpiutil import get_comm_rank_root, mpi
from pyfr.nputil import Quaternion
from pyfr.plugins.common import OutputClock
from pyfr.plugins.mixins import PublishMixin, SeriesWriterMixin
from pyfr.plugins.soln.fluidforce import FluidForceIntegrator
from pyfr.plugins.solver.base import BaseSolverPlugin
from pyfr.util import ndrange, subclass_where


def _subst(tpl, subs):
    return rename_vars(parse_expr(tpl), subs)


class BaseMotion:
    name = None
    needs_force = False

    def __init__(self, intg, cfgsect, tol):
        self.cfg = intg.cfg
        self.cfgsect = cfgsect
        self.ndims = intg.system.ndims
        self.tol = tol

        # Start with no history of how the accelerations are changing
        self.fjerk, self.fajerk = np.zeros(self.ndims), np.zeros(3)

        # Update on the first call, which also chooses the next interval
        self.dt_ode = 0

    @property
    def rmat(self):
        return self.fquat.to_rotmat()

    def frame_params(self):
        return {}

    def should_advance(self, t):
        return True

    def advance(self, t, force=None, moment=None):
        raise NotImplementedError


class PrescribedMotion(BaseMotion):
    name = 'prescribed'

    def __init__(self, intg, cfgsect, tol):
        super().__init__(intg, cfgsect, tol)

        self._simp = Simplifier().simplify_fully

        # Differentiate with respect to t alone
        self._diff = Differentiator({'t'}, set(), set(), lambda n: f'_d_{n}')

        self.kin = self._kinematics()

        # Render the expressions for evaluation on the host
        gen = NPEvalCodeGenerator().generate
        self._hexprs = {k: gen(v) for k, v in self.kin.items()}

        self.advance(intg.tcurr)

    def _cfgexpr(self, name):
        cfg, cfgsect = self.cfg, self.cfgsect

        csubs = cfg.items('constants') | {'pi': str(math.pi)}
        expr = parse_expr(cfg.getexpr(cfgsect, name, '0.0', subs=csubs))

        # Ensure the expression depends upon t alone
        for n in walk_expr(expr):
            if isinstance(n, Var) and n.name != 't':
                raise ValueError(f'Unknown variable {n.name!r} in option '
                                 f'{name!r} of [{cfgsect}]')

        return self._simp(expr)

    def _ddt(self, expr):
        dexpr = self._diff.diff(expr)

        # Seed the tangent of t with one
        return self._simp(rename_vars(dexpr, {'_d_t': Int(1)}))

    def _translation(self):
        kin = {}
        for c in 'xyz'[:self.ndims]:
            kin[f'frame_loc_{c}'] = loc = self._cfgexpr(f'frame-loc-{c}')
            kin[f'frame_velo_{c}'] = velo = self._ddt(loc)
            kin[f'frame_accel_{c}'] = self._ddt(velo)

        return kin

    def _rotation(self):
        ndims, simp, d = self.ndims, self._simp, self._ddt

        if ndims == 2:
            rot = {'rx': Float(0.0), 'ry': Float(0.0),
                   'rz': self._cfgexpr('frame-rot-z')}
            omega = ['0.0', '0.0', 'drz']
            rmat = [['cz', '-sz'], ['sz', 'cz']]
        else:
            rot = {f'r{c}': self._cfgexpr(f'frame-rot-{c}') for c in 'xyz'}

            # Express the body-frame angular velocity by the ZYX Euler rates
            omega = ['drx - drz*sy', 'dry*cx + drz*sx*cy',
                     'drz*cx*cy - dry*sx']

            # Express the rotation matrix by the ZYX Euler angles
            rmat = [['cz*cy', 'cz*sy*sx - sz*cx', 'cz*sy*cx + sz*sx'],
                    ['sz*cy', 'sz*sy*sx + cz*cx', 'sz*sy*cx - cz*sx'],
                    ['-sy', 'cy*sx', 'cy*cx']]

        # Substitute the sines, cosines and rates of the angles
        subs = {f'{f[0]}{c}': _subst(f'{f}(r{c})', rot)
                for f in ('sin', 'cos') for c in 'xyz'}
        subs |= {f'd{k}': d(v) for k, v in rot.items()}

        kin = {}
        for c, w in zip('xyz', omega):
            w = simp(_subst(w, subs))

            kin[f'frame_rot_{c}'] = rot[f'r{c}']
            kin[f'frame_omega_{c}'] = w
            kin[f'frame_alpha_{c}'] = d(w)

        for i, j in ndrange(ndims, ndims):
            kin[f'frame_rmat_{i}{j}'] = simp(_subst(rmat[i][j], subs))

        return kin

    def _body_accel(self, kin):
        ndims = self.ndims
        comps = 'xyz'[:ndims]

        # Resolve the linear acceleration in body axes, R^T*a
        subs = {f'a{j}': kin[f'frame_accel_{c}'] for j, c in enumerate(comps)}
        subs |= {f'R{i}{j}': kin[f'frame_rmat_{i}{j}']
                 for i, j in ndrange(ndims, ndims)}

        bkin = {}
        for i, c in enumerate(comps):
            ba = ' + '.join(f'R{j}{i}*a{j}' for j in range(ndims))
            bkin[f'frame_baccel_{c}'] = self._simp(_subst(ba, subs))

        return bkin

    def _kinematics(self):
        kin = self._translation() | self._rotation()

        return kin | self._body_accel(kin)

    def advance(self, t, force=None, moment=None):
        comps = 'xyz'[:self.ndims]

        def state(kind, comps):
            exprs = [self._hexprs[f'frame_{kind}_{c}'] for c in comps]

            return np.array([npeval(e, {'t': t}) for e in exprs], dtype=float)

        self.floc, self.fvelo = state('loc', comps), state('velo', comps)
        self.faccel = state('accel', comps)
        self.fquat = Quaternion.from_euler(*state('rot', 'xyz'))
        self.fomega, self.falpha = state('omega', 'xyz'), state('alpha', 'xyz')

        self.tode_last = t


class FreeMotion(BaseMotion):
    name = 'free'
    needs_force = True

    # Safety and maximum growth factors for the update interval
    _saffac = 0.8
    _maxfac = 2

    def __init__(self, intg, cfgsect, tol):
        super().__init__(intg, cfgsect, tol)

        cfg, ndims = self.cfg, self.ndims

        self._parse_dof()

        self.mass = cfg.getfloat(cfgsect, 'mass')
        if ndims == 2:
            self.inertia = cfg.getfloat(cfgsect, 'inertia')
        else:
            inertia = cfg.getliteral(cfgsect, 'inertia')
            self.inertia = np.array(inertia).reshape(3, 3)

        def vec(name):
            v = cfg.getliteral(cfgsect, name, (0,)*ndims)

            return np.array(v, dtype=float)

        self.floc, self.fvelo = vec('frame-loc0'), vec('frame-velo0')
        self.fquat = self._parse_rot0()
        self.fomega = self._rvec('frame-omega0')

        # Leave the accelerations for the first update to take from the forces
        self.faccel, self.falpha = np.zeros(ndims), np.zeros(3)

        # Bound the error in the state between updates
        self._atol = cfg.getfloat(cfgsect, 'atol', 0)
        self._rtol = cfg.getfloat(cfgsect, 'rtol', 0)

        self.tode_last = intg.tcurr

        self.kin = self._kinematics()

    def _kinematics(self):
        ndims = self.ndims

        # Refer to the state at the last update as runtime kernel arguments
        kin = {k: parse_expr(f'nirf_frame[{i}]')
               for i, k in enumerate(self.frame_params())}
        tau = _subst('t - T', {'T': kin['frame_tode']})

        def subs(c, **names):
            state = {k: kin[f'frame_{v}_{c}'] for k, v in names.items()}

            return state | {'T': tau}

        # Extrapolate the linear state with the acceleration linear in time
        for c in 'xyz'[:ndims]:
            s = subs(c, L='loc', V='velo', A='accel', J='jerk', B='baccel',
                     K='bjerk')

            kin |= {
                f'frame_loc_{c}': _subst('L + T*(V + T*(0.5*A + J*T/6.0))', s),
                f'frame_velo_{c}': _subst('V + T*(A + 0.5*J*T)', s),
                f'frame_baccel_{c}': _subst('B + K*T', s)
            }

        # Zero the rates and the angles turned through about x and y in 2D
        psubs = {f'P{i}': Float(0.0) for i in range(3)}
        if ndims == 2:
            kin |= {f'frame_{k}_{c}': Float(0.0)
                    for k in ('omega', 'alpha') for c in 'xy'}

        # Extrapolate the angular state likewise
        for i, c in enumerate('xyz'):
            if f'frame_ajerk_{c}' in kin:
                s = subs(c, W='omega', A='alpha', J='ajerk')

                kin |= {
                    f'frame_omega_{c}': _subst('W + T*(A + 0.5*J*T)', s),
                    f'frame_alpha_{c}': _subst('A + J*T', s)
                }
                psubs[f'P{i}'] = _subst('T*(W + T*(0.5*A + J*T/6.0))', s)

        # Rotate the orientation through those angles, to second order
        psubs |= {f'R{i}{k}': kin[f'frame_rmat_{i}{k}']
                  for i, k in ndrange(ndims, ndims)}
        skew = [['0.0', '-P2', 'P1'], ['P2', '0.0', '-P0'],
                ['-P1', 'P0', '0.0']]

        for i, j in ndrange(ndims, ndims):
            drot = [f'{skew[k][j]} + 0.5*P{k}*P{j}' for k in range(ndims)]
            drot[j] += ' + 1.0 - 0.5*(P0*P0 + P1*P1 + P2*P2)'

            rij = ' + '.join(f'R{i}{k}*({d})' for k, d in enumerate(drot))
            kin[f'frame_rmat_{i}{j}'] = _subst(rij, psubs)

        return kin

    def _rvec(self, name):
        cfg, cfgsect = self.cfg, self.cfgsect

        if self.ndims == 3:
            v = cfg.getliteral(cfgsect, name, (0,)*3)
        elif np.isscalar(v := cfg.getliteral(cfgsect, name, 0)):
            v = [0, 0, v]
        else:
            raise ValueError(f'{name} must be a scalar in 2D')

        return np.array(v, dtype=float)

    def _parse_dof(self):
        comps = 'xyz'[:self.ndims]
        rcomps = 'z' if self.ndims == 2 else 'xyz'
        all_dof = [*comps, *(f'r{c}' for c in rcomps)]

        # Free every degree of freedom unless told otherwise
        dof_str = self.cfg.get(self.cfgsect, 'dof', ','.join(all_dof))
        if dof_str.strip().lower() in ('', 'none'):
            free_dof = set()
        else:
            free_dof = {s.strip() for s in dof_str.split(',')}
            if invalid := free_dof - set(all_dof):
                raise ValueError(f'Invalid DOF: {invalid}. Valid: {all_dof}')

        self._trans_mask = np.array([c in free_dof for c in comps])
        self._rot_mask = np.array([f'r{c}' in free_dof for c in 'xyz'])

    def _parse_rot0(self):
        cfg, cfgsect = self.cfg, self.cfgsect

        if cfg.hasopt(cfgsect, 'frame-rot0-euler'):
            return Quaternion.from_euler(*self._rvec('frame-rot0-euler'))
        elif cfg.hasopt(cfgsect, 'frame-rot0-quat'):
            q = Quaternion(cfg.getliteral(cfgsect, 'frame-rot0-quat'))

            if self.ndims == 2 and q.q[1:3].any():
                raise ValueError('frame-rot0-quat must be about z in 2D')

            return q.normalised()
        else:
            return Quaternion([1, 0, 0, 0])

    def frame_params(self):
        ndims = self.ndims
        rmat = self.rmat[:ndims, :ndims]

        # Resolve the linear acceleration and its rate of change
        baccel = rmat.T @ self.faccel
        wxb = np.cross(self.fomega, np.pad(baccel, (0, 3 - ndims)))
        bjerk = rmat.T @ self.fjerk - wxb[:ndims]

        lin = {'loc': self.floc, 'velo': self.fvelo, 'accel': self.faccel,
               'jerk': self.fjerk, 'baccel': baccel, 'bjerk': bjerk}
        ang = {'omega': self.fomega, 'alpha': self.falpha,
               'ajerk': self.fajerk}

        ev = {'frame_tode': self.tode_last}
        ev |= {f'frame_{k}_{c}': v[i] for k, v in lin.items()
               for i, c in enumerate('xyz'[:ndims])}

        # Pass only the rates about z in 2D
        ev |= {f'frame_{k}_{c}': v[i] for k, v in ang.items()
               for i, c in enumerate('xyz') if ndims == 3 or c == 'z'}

        return ev | {f'frame_rmat_{i}{j}': rmat[i, j]
                     for i, j in ndrange(ndims, ndims)}

    def should_advance(self, t):
        return t - self.tode_last >= self.dt_ode - self.tol

    def _next_interval(self, dt, errs, mags):
        facs = [self._maxfac]

        # Scale the interval so each part of the state meets its tolerance
        for err, mag in zip(errs, mags):
            if err:
                tol = self._atol + self._rtol*mag
                facs.append((self._saffac*tol / err)**(1/3))

        return dt*min(facs)

    def advance(self, t, force, moment):
        ndims, norm = self.ndims, np.linalg.norm

        dt = t - self.tode_last

        # Move the state to where the extrapolation shown to the flow has it
        fomega = self.fomega + dt*(self.falpha + 0.5*dt*self.fajerk)
        phi = dt*(self.fomega + dt*(0.5*self.falpha + dt*self.fajerk/6))
        self.fquat = (self.fquat*Quaternion([1, *(0.5*phi)])).normalised()

        fvelo = self.fvelo + dt*(self.faccel + 0.5*dt*self.fjerk)
        self.floc += dt*(self.fvelo + dt*(0.5*self.faccel + dt*self.fjerk/6))

        # Take the accelerations from the forces on the state reached
        if ndims == 2:
            falpha = np.array([0, 0, moment[0] / self.inertia])
            falpha *= self._rot_mask
        else:
            gyro = np.cross(fomega, self.inertia @ fomega)

            # Solve for the angular acceleration about the free axes alone
            m = self._rot_mask
            falpha = np.zeros(3)
            falpha[m] = np.linalg.solve(self.inertia[np.ix_(m, m)],
                                        (moment - gyro)[m])

        # Rotate the body-axis force into lab axes for the acceleration
        faccel = self.rmat[:ndims, :ndims] @ force / self.mass
        faccel *= self._trans_mask

        # Estimate the errors in the velocities
        errs = [0.5*dt*norm(faccel - self.faccel - dt*self.fjerk),
                0.5*dt*norm(falpha - self.falpha - dt*self.fajerk),
                norm(phi)**3 / 6]
        mags = [norm(fvelo), norm(fomega), 1]
        self.dt_ode = self._next_interval(dt, errs, mags)

        # Difference the accelerations for the next extrapolation
        if dt > 0:
            self.fjerk = (faccel - self.faccel) / dt
            self.fajerk = (falpha - self.falpha) / dt

        self.fomega, self.falpha = fomega, falpha
        self.fvelo, self.faccel = fvelo, faccel

        self.tode_last = t


class NIRFPlugin(PublishMixin, SeriesWriterMixin, BaseSolverPlugin):
    name = 'nirf'
    systems = 'euler|navier-stokes'
    dimensions = '2|3'

    _sdata_dtype = np.dtype([
        ('origin', 'f8', 3), ('loc', 'f8', 3), ('velo', 'f8', 3),
        ('accel', 'f8', 3), ('jerk', 'f8', 3), ('quat', 'f8', 4),
        ('omega', 'f8', 3), ('alpha', 'f8', 3), ('ajerk', 'f8', 3),
        ('tode_last', 'f8'), ('dt_ode', 'f8')
    ])

    def __init__(self, intg, cfgsect):
        super().__init__(intg, cfgsect)

        cfg, ndims = self.cfg, self.ndims

        # Track the time the frame was last advanced to
        self._tadv = None

        # Cache the forces with the time they were integrated at
        self._forces = (None, None)

        # Read the centre of rotation, about which moments are also taken
        origin = cfg.getliteral(cfgsect, 'centre-of-rot', (0,)*ndims)
        self.origin = np.array(origin, dtype=float)

        motioncls = subclass_where(BaseMotion, name=cfg.get(cfgsect, 'motion'))
        self.motion = m = motioncls(intg, cfgsect, self.tol)

        if (sdata := intg.initstate.get(self.sprefix)) is not None:
            self._restore_state(sdata)

        intg.serialiser.register(self.sprefix,
                                 lambda: self._serialise_data(intg))

        externs = self._init_frame(intg)

        self._transform_bcs(intg, externs)

        # Bind any runtime frame parameters to the kernels
        for eles in intg.system.ele_map.values():
            for name, (spec, value) in externs.items():
                eles.set_external(name, spec, value=value)

        self._init_forces(intg)

        if not intg.isrestart:
            self._transform_ics(intg)

        gen = BaseCodeGenerator().generate

        def texts(kind, comps):
            return [gen(m.kin[f'frame_{kind}_{c}']) for c in comps]

        # Render the frame parameters for the source term kernels
        tplargs = {
            'frame_omega': texts('omega', 'xyz'),
            'frame_alpha': texts('alpha', 'xyz'),
            'frame_baccel': texts('baccel', 'xyz'[:ndims]),
            'frame_origin': self.origin.tolist()
        }

        for eles in intg.system.ele_map.values():
            eles.add_src_macro('pyfr.plugins.solver.kernels.macros.nirf',
                               'nirf_source', tplargs, ploc=True, soln=True)

    def _restore_state(self, sdata):
        ndims, m = self.ndims, self.motion

        m.floc = np.array(sdata['loc'][:ndims])
        m.fvelo = np.array(sdata['velo'][:ndims])
        m.faccel = np.array(sdata['accel'][:ndims])
        m.fjerk = np.array(sdata['jerk'][:ndims])
        m.fquat = Quaternion(sdata['quat'])
        m.fomega = np.array(sdata['omega'])
        m.falpha = np.array(sdata['alpha'])
        m.fajerk = np.array(sdata['ajerk'])
        m.tode_last = float(sdata['tode_last'])
        m.dt_ode = float(sdata['dt_ode'])

    def _body_frame(self, kin, pos):
        ndims = self.ndims
        comps, vkeys = 'xyz'[:ndims], 'uvw'[:ndims]
        simp, gen = Simplifier().simplify_fully, BaseCodeGenerator().generate

        subs = {f'X{i}': Float(v) for i, v in enumerate(self.origin.tolist())}
        subs |= {f'P{i}': p for i, p in enumerate(pos)}
        subs |= {f'L{i}': kin[f'frame_loc_{c}'] for i, c in enumerate(comps)}
        subs |= {f'V{i}': kin[f'frame_velo_{c}'] for i, c in enumerate(comps)}
        subs |= {f'W{i}': kin[f'frame_omega_{c}'] for i, c in enumerate('xyz')}
        subs |= {f'R{i}{j}': kin[f'frame_rmat_{i}{j}']
                 for i, j in ndrange(ndims, ndims)}

        # Express the lab-frame position, x_lab = R*(x_body - x0) + x0 + loc
        xlab = []
        for i in range(ndims):
            rx = ' + '.join(f'R{i}{j}*(P{j} - X{j})' for j in range(ndims))
            xlab.append(_subst(f'{rx} + X{i} + L{i}', subs))

        def lab_position(node):
            if node in pos:
                return xlab[pos.index(node)]
            else:
                return node.map(lab_position)

        # Form r x omega, with r zero out of plane in 2D
        r = [f'(P{i} - X{i})' if i < ndims else '0.0' for i in range(3)]
        rxw = [f'W{k}*{r[j]} - W{j}*{r[k]}'
               for j, k in [(1, 2), (2, 0), (0, 1)][:ndims]]

        # Express the body-frame velocity, u_body = R^T*(u_lab - V) - omega x r
        ubody = []
        for i, c in enumerate(rxw):
            rtu = ' + '.join(f'R{j}{i}*(U{j} - V{j})' for j in range(ndims))
            ubody.append(f'{rtu} + {c}')

        def body_frame(cfgsect, exprs):
            exprs = {k: parse_expr(v) for k, v in exprs.items()}

            # Evaluate position-dependent expressions at lab-frame points
            lab = {k: lab_position(e) for k, e in exprs.items()}
            rexprs = {k: e for k, e in lab.items() if e is not exprs[k]}

            # Take a velocity given with other variables as a lab-frame one
            if set(vkeys) < exprs.keys():
                usubs = subs | {f'U{i}': lab[k] for i, k in enumerate(vkeys)}
                rexprs |= {k: _subst(u, usubs) for k, u in zip(vkeys, ubody)}

            # Parenthesise, as these are pasted into larger expressions
            return {k: f'({gen(simp(e))})' for k, e in rexprs.items()}

        return body_frame

    def _frame_vals(self):
        return np.array([list(self.motion.frame_params().values())])

    def _init_frame(self, intg):
        vals = self._frame_vals()

        # Hold any runtime frame parameters in a matrix the kernels share
        if vals.size:
            self._frame = intg.backend.matrix(vals.shape, initval=vals)
            spec = f'in broadcast fpdtype_t[{vals.size}]'

            return {'nirf_frame': (spec, self._frame)}
        else:
            self._frame = None

            return {}

    def _transform_bcs(self, intg, externs):
        pos = [parse_expr(f'ploc[{i}]') for i in range(self.ndims)]
        body_frame = self._body_frame(self.motion.kin, pos)

        # Offer the frame parameters as externs to the rewritten expressions
        intg.system.rewrite_bc_exprs(body_frame, externs)

    def _init_forces(self, intg):
        cfg, cfgsect = self.cfg, self.cfgsect

        # Write output only if given a file and a boundary for the forces
        self._has_output = (cfg.hasopt(cfgsect, 'file') and
                            cfg.hasopt(cfgsect, 'boundary'))

        # Set up the force integration if the body or the output needs it
        if self.motion.needs_force or self._has_output:
            if not cfg.hasopt(cfgsect, 'quad-deg'):
                order = cfg.getint('solver', 'order')
                cfg.set(cfgsect, 'quad-deg', max(order, 1))

            self._ff_int = FluidForceIntegrator(
                intg, cfgsect, cfg.get(cfgsect, 'boundary'), self.origin
            )

        if self._has_output:
            if cfg.hasopt(cfgsect, 'dt-out'):
                dt_out = cfg.getfloat(cfgsect, 'dt-out')

                # Register our output times with the integrator
                self._clock = OutputClock(intg, dt_out, self.tol)

                # Write the first record of a new run at its start
                if not intg.isrestart:
                    self._clock.tlast -= dt_out
            else:
                self._clock = None
                self.nsteps_out = cfg.getint(cfgsect, 'nsteps-out', 1)

            # The root rank needs to open the output file
            _, rank, root = get_comm_rank_root()
            if rank == root:
                fields = self._state_fields + self._force_fields
                self._init_series(intg, fields)

    @property
    def _state_fields(self):
        comps = 'xyz'[:self.ndims]
        rcomps = 'z' if self.ndims == 2 else 'xyz'

        fields = [f'{k}_{c}' for k in ('rot', 'omega', 'omega_dot')
                  for c in rcomps]
        fields += [f'{k}_{c}' for k in ('loc', 'velo', 'accel') for c in comps]

        return fields

    @property
    def _force_fields(self):
        comps = 'xyz'[:self.ndims]
        rcomps = 'z' if self.ndims == 2 else 'xyz'

        return [f'f{c}' for c in comps] + [f'm{c}' for c in rcomps]

    def _transform_ics(self, intg):
        ndims, m = self.ndims, self.motion

        # Freeze the frame parameters at their values at the start of the run
        state = {'loc': m.floc, 'velo': m.fvelo, 'omega': m.fomega}
        kin = {f'frame_{k}_{c}': Float(float(v))
               for k, vals in state.items() for c, v in zip('xyz', vals)}
        kin |= {f'frame_rmat_{i}{j}': Float(float(m.rmat[i, j]))
                for i, j in ndrange(ndims, ndims)}

        body_frame = self._body_frame(kin, [Var(c) for c in 'xyz'[:ndims]])

        intg.system.rewrite_ic_exprs(body_frame)

    def _integrate_forces(self, intg):
        if self._forces[0] != intg.tcurr:
            comm, rank, root = get_comm_rank_root()

            # Sum the pressure and viscous forces over all ranks
            fm = self._ff_int(intg).sum(axis=0)
            comm.Allreduce(mpi.IN_PLACE, fm, op=mpi.SUM)

            self._forces = (intg.tcurr, (fm[:self.ndims], fm[self.ndims:]))

        return self._forces[1]

    def _advance(self, intg, due=False):
        t, m = intg.tcurr, self.motion

        if self._tadv != t and (due or m.should_advance(t)):
            forces = self._integrate_forces(intg) if m.needs_force else ()
            m.advance(t, *forces)

            # Pass the new frame parameters on to the kernels
            if self._frame is not None:
                self._frame.set(self._frame_vals())
                intg.invalidate_rhs()

            self._tadv = t

    def _output_due(self, intg):
        if not self._has_output:
            return False
        elif self._clock is None:
            return intg.nacptsteps % self.nsteps_out == 0
        else:
            return self._clock.due(intg.tcurr)

    def __call__(self, intg):
        due = self._output_due(intg)

        # Bring the frame up to date whenever its state is to be written
        self._advance(intg, due)

        _, rank, root = get_comm_rank_root()
        m, nr = self.motion, 1 if self.ndims == 2 else 3
        euler = m.fquat.to_euler()

        state = [*euler[-nr:], *m.fomega[-nr:], *m.falpha[-nr:],
                 *m.floc, *m.fvelo, *m.faccel]

        # Publish the frame state for use by triggers
        if rank == root:
            self._publish(intg, **dict(zip(self._state_fields, state)))

        if due:
            # Advance the output clock to the most recent due time
            if self._clock is not None:
                self._clock.advance(intg.tcurr)

            force, moment = self._integrate_forces(intg)

            # Lay the row out as angular state, linear state, then forces
            if rank == root:
                self._write(intg.tcurr, [*state, *force, *moment])

    def _serialise_data(self, intg):
        # Bring the frame up to date, as its state is about to be saved
        self._advance(intg, True)

        m, pad = self.motion, (0, 3 - self.ndims)

        # Pad the linear vectors to three components for the saved state
        vecs = (self.origin, m.floc, m.fvelo, m.faccel, m.fjerk)
        lin = [np.pad(v, pad) for v in vecs]
        sdata = (*lin, m.fquat.q, m.fomega, m.falpha, m.fajerk, m.tode_last,
                 m.dt_ode)

        return np.void(sdata, dtype=self._sdata_dtype)
