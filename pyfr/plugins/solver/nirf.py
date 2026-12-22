from dataclasses import dataclass, replace
from functools import cached_property
import math

import numpy as np

from pyfr.dsl import BaseCodeGenerator, Simplifier, parse_expr
from pyfr.dsl.derivs import Differentiator
from pyfr.dsl.nodes import Float, Int, Var
from pyfr.dsl.rewriter import rename_vars
from pyfr.exprs import ExprEvaluator
from pyfr.mpiutil import get_comm_rank_root, mpi
from pyfr.nputil import Quaternion
from pyfr.plugins.common import OutputClock
from pyfr.plugins.mixins import PublishMixin, SeriesWriterMixin
from pyfr.plugins.soln.fluidforce import FluidForceIntegrator
from pyfr.plugins.solver.base import BaseSolverPlugin
from pyfr.util import ndrange, subclass_where


def _subst(tpl, subs):
    return rename_vars(parse_expr(tpl), subs)


@dataclass
class FrameState:
    loc: np.ndarray
    velo: np.ndarray
    accel: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    alpha: np.ndarray


@dataclass
class FreeFrameState(FrameState):
    jerk: np.ndarray
    ajerk: np.ndarray
    tode: float
    dt_ode: float


class BaseMotion:
    name = None
    needs_force = False

    def __init__(self, intg, cfgsect, tol):
        self.cfg = intg.cfg
        self.cfgsect = cfgsect
        self.ndims = intg.system.ndims
        self.tol = tol

    @property
    def rmat(self):
        return Quaternion(self.state.quat).to_rotmat()

    def restore(self, saved):
        pass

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

        # Evaluate the expressions together on the host
        self._eval = ExprEvaluator(list(self.kin.values()))

        self.advance(intg.tcurr)

    def _cfgexpr(self, name):
        cfg, cfgsect = self.cfg, self.cfgsect

        csubs = cfg.items('constants') | {'pi': str(math.pi)}
        expr = parse_expr(cfg.getexpr(cfgsect, name, '0.0', subs=csubs))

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
        vals = dict(zip(self.kin, self._eval({'t': t})))

        def vec(kind, comps):
            return np.array([vals[f'frame_{kind}_{c}'] for c in comps],
                            dtype=float)

        self.state = FrameState(
            loc=vec('loc', comps), velo=vec('velo', comps),
            accel=vec('accel', comps),
            quat=Quaternion.from_euler(*vec('rot', 'xyz')).q,
            omega=vec('omega', 'xyz'), alpha=vec('alpha', 'xyz')
        )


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

        # Leave the accelerations and their rates for the first update, which
        # a zero interval brings about on the first call
        self.state = FreeFrameState(
            loc=vec('frame-loc0'), velo=vec('frame-velo0'),
            accel=np.zeros(ndims), quat=self._parse_rot0().q,
            omega=self._rvec('frame-omega0'), alpha=np.zeros(3),
            jerk=np.zeros(ndims), ajerk=np.zeros(3), tode=intg.tcurr,
            dt_ode=0.0
        )

        # Bound the error in the state between updates
        self._atol = cfg.getfloat(cfgsect, 'atol', 0)
        self._rtol = cfg.getfloat(cfgsect, 'rtol', 0)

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

            kin[f'frame_loc_{c}'] = _subst('L + T*(V + T*(0.5*A + J*T/6.0))',
                                           s)
            kin[f'frame_velo_{c}'] = _subst('V + T*(A + 0.5*J*T)', s)
            kin[f'frame_baccel_{c}'] = _subst('B + K*T', s)

        # Zero the rates and the angles turned through about x and y in 2D
        psubs = {f'P{i}': Float(0.0) for i in range(3)}
        if ndims == 2:
            kin |= {f'frame_{k}_{c}': Float(0.0)
                    for k in ('omega', 'alpha') for c in 'xy'}

        # Extrapolate the angular state likewise
        for i, c in enumerate('xyz'):
            if f'frame_ajerk_{c}' in kin:
                s = subs(c, W='omega', A='alpha', J='ajerk')

                kin[f'frame_omega_{c}'] = _subst('W + T*(A + 0.5*J*T)', s)
                kin[f'frame_alpha_{c}'] = _subst('A + J*T', s)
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
        else:
            v = [0, 0, cfg.getfloat(cfgsect, name, 0)]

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
        ndims, s = self.ndims, self.state
        rmat = self.rmat[:ndims, :ndims]

        # Resolve the linear acceleration and its rate of change
        baccel = rmat.T @ s.accel
        wxb = np.cross(s.omega, np.pad(baccel, (0, 3 - ndims)))
        bjerk = rmat.T @ s.jerk - wxb[:ndims]

        lin = {'loc': s.loc, 'velo': s.velo, 'accel': s.accel,
               'jerk': s.jerk, 'baccel': baccel, 'bjerk': bjerk}
        ang = {'omega': s.omega, 'alpha': s.alpha, 'ajerk': s.ajerk}

        ev = {'frame_tode': s.tode}
        ev |= {f'frame_{k}_{c}': v[i] for k, v in lin.items()
               for i, c in enumerate('xyz'[:ndims])}

        # Add the angular state about each axis of rotation
        ev |= {f'frame_{k}_{c}': v[i] for k, v in ang.items()
               for i, c in enumerate('xyz') if ndims == 3 or c == 'z'}

        ev |= {f'frame_rmat_{i}{j}': rmat[i, j]
               for i, j in ndrange(ndims, ndims)}

        return ev

    def restore(self, saved):
        self.state = replace(self.state, **saved)

    def should_advance(self, t):
        return t - self.state.tode >= self.state.dt_ode - self.tol

    def _next_interval(self, dt, errs, mags):
        facs = [self._maxfac]

        # Scale the interval to meet each tolerance; the error goes as dt**3
        for err, mag in zip(errs, mags):
            if err:
                tol = self._atol + self._rtol*mag
                facs.append(math.cbrt(self._saffac*tol / err))

        return dt*min(facs)

    def advance(self, t, force, moment):
        ndims, norm, s = self.ndims, np.linalg.norm, self.state

        dt = t - s.tode

        # Move the state to where the extrapolation shown to the flow has it
        omega = s.omega + dt*(s.alpha + 0.5*dt*s.ajerk)
        phi = dt*(s.omega + dt*(0.5*s.alpha + dt*s.ajerk/6))
        quat = (Quaternion(s.quat)*Quaternion([1, *(0.5*phi)])).normalised()

        velo = s.velo + dt*(s.accel + 0.5*dt*s.jerk)
        loc = s.loc + dt*(s.velo + dt*(0.5*s.accel + dt*s.jerk/6))

        # Take the accelerations from the forces on the state reached
        if ndims == 2:
            alpha = np.array([0, 0, moment[0] / self.inertia])
            alpha *= self._rot_mask
        else:
            gyro = np.cross(omega, self.inertia @ omega)

            # Solve for the angular acceleration about the free axes alone
            m = self._rot_mask
            alpha = np.zeros(3)
            alpha[m] = np.linalg.solve(self.inertia[np.ix_(m, m)],
                                       (moment - gyro)[m])

        # Rotate the body-axis force into lab axes for the acceleration
        accel = quat.to_rotmat()[:ndims, :ndims] @ force / self.mass
        accel *= self._trans_mask

        # Estimate the errors in the velocities
        errs = [0.5*dt*norm(accel - s.accel - dt*s.jerk),
                0.5*dt*norm(alpha - s.alpha - dt*s.ajerk),
                norm(phi)**3 / 6]
        mags = [norm(velo), norm(omega), 1]
        dt_ode = self._next_interval(dt, errs, mags)

        # Difference the accelerations for the next extrapolation
        if dt > 0:
            jerk, ajerk = (accel - s.accel) / dt, (alpha - s.alpha) / dt
        else:
            jerk, ajerk = s.jerk, s.ajerk

        self.state = FreeFrameState(
            loc=loc, velo=velo, accel=accel, quat=quat.q, omega=omega,
            alpha=alpha, jerk=jerk, ajerk=ajerk, tode=t, dt_ode=dt_ode
        )


class NIRFPlugin(PublishMixin, SeriesWriterMixin, BaseSolverPlugin):
    name = 'nirf'
    when = {'system': 'euler|navier-stokes'}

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
        self.motion = motioncls(intg, cfgsect, self.tol)

        if (sdata := intg.initstate.get(self.sprefix)) is not None:
            self._restore_data(sdata)

        intg.serialiser.register(self.sprefix,
                                 lambda: self._serialise_data(intg))

        externs = self._init_frame(intg)

        self._transform_bcs(intg, externs)
        self._init_source(intg, externs)
        self._init_forces(intg)

        if not intg.isrestart:
            self._transform_ics(intg)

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

    def _init_source(self, intg, externs):
        kin, gen = self.motion.kin, BaseCodeGenerator().generate

        def texts(kind, comps):
            return [gen(kin[f'frame_{kind}_{c}']) for c in comps]

        # Render the frame parameters for the source term kernels
        tplargs = {
            'frame_omega': texts('omega', 'xyz'),
            'frame_alpha': texts('alpha', 'xyz'),
            'frame_baccel': texts('baccel', 'xyz'[:self.ndims]),
            'frame_origin': self.origin.tolist()
        }

        for eles in intg.system.ele_map.values():
            # Bind any runtime frame parameters to the kernels
            for name, (spec, value) in externs.items():
                eles.srcdefs.extern(name, spec, value=value)

            eles.add_src_macro('pyfr.plugins.solver.kernels.macros.nirf',
                               'nirf_source', tplargs, ploc=True, soln=True)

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

                # Register our output times and write the initial record
                self._clock = OutputClock(intg, dt_out, initial=True)
            else:
                self._clock = None
                self.nsteps_out = cfg.getint(cfgsect, 'nsteps-out', 1)

            # The root rank needs to open the output file
            _, rank, root = get_comm_rank_root()
            if rank == root:
                fields = self._state_fields + self._force_fields
                self._init_series(intg, fields)

    @cached_property
    def _state_fields(self):
        comps = 'xyz'[:self.ndims]
        rcomps = 'z' if self.ndims == 2 else 'xyz'

        fields = [f'{k}_{c}' for k in ('rot', 'omega', 'omega_dot')
                  for c in rcomps]
        fields += [f'{k}_{c}' for k in ('loc', 'velo', 'accel') for c in comps]

        return fields

    @cached_property
    def _force_fields(self):
        comps = 'xyz'[:self.ndims]
        rcomps = 'z' if self.ndims == 2 else 'xyz'

        return [f'f{c}' for c in comps] + [f'm{c}' for c in rcomps]

    def _transform_ics(self, intg):
        ndims, m = self.ndims, self.motion
        s = m.state

        # Freeze the frame parameters at their values at the start of the run
        state = {'loc': s.loc, 'velo': s.velo, 'omega': s.omega}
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
            return self._clock.is_due(intg.tcurr)

    def __call__(self, intg):
        due = self._output_due(intg)

        # Bring the frame up to date whenever its state is to be written
        self._advance(intg, due=due)

        _, rank, root = get_comm_rank_root()
        s, nr = self.motion.state, 1 if self.ndims == 2 else 3
        euler = Quaternion(s.quat).to_euler()

        state = [*euler[-nr:], *s.omega[-nr:], *s.alpha[-nr:],
                 *s.loc, *s.velo, *s.accel]

        # Publish the frame state for use by triggers
        if rank == root:
            self._publish(intg, **dict(zip(self._state_fields, state)))

        if due:
            # Advance the output clock to the most recent due time
            if self._clock is not None:
                self._clock.advance_to(intg.tcurr)

            force, moment = self._integrate_forces(intg)

            # Lay the row out as angular state, linear state, then forces
            if rank == root:
                self._write(intg.tcurr, [*state, *force, *moment])

    def _restore_data(self, sdata):
        # Hand the motion every saved field but our centre of rotation
        saved = {k: sdata[k].copy() for k in sdata.dtype.names
                 if k != 'origin'}

        self.motion.restore(saved)

    def _serialise_data(self, intg):
        # Bring the frame up to date, as its state is about to be saved
        self._advance(intg, due=True)

        # Save the centre of rotation alongside the state of the motion
        vals = {'origin': self.origin} | vars(self.motion.state)
        dtype = [(k, 'f8', np.shape(v)) for k, v in vals.items()]

        return np.void(tuple(vals.values()), dtype=dtype)
