from collections import defaultdict, deque, namedtuple
from functools import cached_property
import itertools as it
import re
import sys
import time

import numpy as np

from pyfr.cache import memoize
from pyfr.integrators.registers import (RegisterMeta, ScalarRegister,
                                        VectorRegister)
from pyfr.mpiutil import get_comm_rank_root, mpi, scal_coll
from pyfr.plugins import get_plugin
from pyfr.plugins.triggers import TriggerManager
from pyfr.progress import NullProgressBar, format_dofs
from pyfr.writers.serialise import Serialiser


StepInfo = namedtuple('StepInfo', 'dt action err wtime stages',
                      defaults=(None,))


def _common_plugin_prop(attr):
    def wrapfn(fn):
        @property
        def newfn(self):
            if not (p := getattr(self, attr)):
                wt = self._plugin_wtimes

                t = time.perf_counter()
                p = fn(self)
                wt['common', None] += time.perf_counter() - t

                setattr(self, attr, p)

            return p
        return newfn
    return wrapfn


def kernel_getter(fn):
    @memoize
    def newfn(self, *args, **kwargs):
        return [fn(self, emats, *args, **kwargs)
                for emats in self.system.ele_banks]
    return newfn


class BaseIntegrator(metaclass=RegisterMeta):
    def __init__(self, backend, mesh, initsoln, cfg):
        self.backend = backend
        self.isrestart = initsoln is not None
        self.cfg = cfg
        prevcfgs = initsoln.prevcfgs if initsoln else {}
        self.prevcfgs = {k: v.tostr() for k, v in prevcfgs.items()}

        # Serialised state of the solution we are restarting from
        self.initstate = initsoln.state if initsoln else {}

        # Register our pointwise kernels
        backend.pointwise.register('pyfr.integrators.kernels.add')
        backend.pointwise.register('pyfr.integrators.kernels.add_with_comp')

        # Start time
        self.tstart = cfg.getfloat('solver-time-integrator', 'tstart', 0.0)
        self.tend = cfg.getfloat('solver-time-integrator', 'tend')

        # Index of the register number containing the solution
        self.idxcurr = 0

        # Current time; defaults to tstart unless restarting
        if self.isrestart:
            stats = initsoln.stats
            self.tcurr = stats.getfloat('solver-time-integrator', 'tcurr')
        else:
            self.tcurr = self.tstart

        # Kahan compensated summation for tcurr accumulation
        self._tcurr_comp = 0.0

        # List of target times to advance to
        self.tlist = deque([self.tend])

        # Accepted and rejected step counters
        self.nacptsteps = 0
        self.nrjctsteps = 0
        self.nrhsevals = 0

        # Current and minimum time steps
        self.dt = cfg.getfloat('solver-time-integrator', 'dt')
        self.dtmin = cfg.getfloat('solver-time-integrator', 'dt-min', 1e-12)

        # Look-ahead window for smoothing dt near target times
        self._dt_lookhead = cfg.getint('solver-time-integrator',
                                       'dt-lookahead', 10)

        # Extract the UUID of the mesh (to be saved with solutions)
        self.mesh_uuid = mesh.uuid

        self._invalidate_caches()

        # Record the starting wall clock time
        self._wstart = time.perf_counter()

        # Record the total amount of time spent in each plugin
        self._plugin_wtimes = defaultdict(lambda: 0)

        # Track which plugins have been started
        self._started_plugins = set()

        # Abort computation
        self._abort = False
        self._abort_reason = ''

        # Saving serialised data to checkpoint files
        self.serialiser = Serialiser()

        # Trigger manager for conditional plugin execution
        self.triggers = TriggerManager()

        # Progress bar; the CLI installs a real one when running interactively
        self.progress = NullProgressBar()

    def _setup_progress(self):
        if self.controller_has_variable_dt:
            self.progress.add_status_field(lambda: f'dt = {self.dt:.2e}')

        def dofs():
            wtime = time.perf_counter() - self._wstart
            if wtime > 0:
                return format_dofs(self.gndofs*self.nrhsevals / wtime)
            else:
                return None

        self.progress.add_status_field(dofs)

    def _rhs(self, t, uin, uout):
        self.system.rhs(t, uin, uout)
        self.nrhsevals += 1

    def plugin_abort(self, reason):
        self._abort = True
        self._abort_reason = self._abort_reason or reason

    def plugin_end(self):
        self.tend = self.tcurr
        self.tlist.clear()

    def fire_trigger(self, name):
        self.triggers.fire(name)

    def _get_plugins(self, initsoln):
        # Parse trigger sections (system exists, ele_map available)
        self.triggers.parse_config(self)

        # Restore trigger state from checkpoint if restarting
        if initsoln:
            self.triggers.restore(initsoln.state)

        plugins = []

        # Order the solver plugins ahead of the solution plugins
        sects = sorted(self.cfg.sections(),
                       key=lambda s: s.startswith('soln-plugin-'))

        for s in sects:
            if (m := re.match('(soln|solver)-plugin-(.+?)(?:-(.+))?$', s)):
                cfgsect, ptype, name, suffix = m[0], m[1], m[2], m[3]

                if ptype == 'solver' and suffix:
                    raise ValueError(f'solver-plugin-{name} cannot have a '
                                     'suffix')

                args = (ptype, name, self, cfgsect)
                if ptype == 'soln':
                    args += (suffix, )

                # Instantiate
                plugins.append(get_plugin(*args))

        # Restore and register plugin trigger activation states
        self._init_plugin_activated(plugins, initsoln)

        return plugins

    def _init_plugin_activated(self, plugins, initsoln):
        # Identify plugins using activate mode
        aplugins = [p for p in plugins
                    if p.trigger_cond and p.trigger_action == 'activate']

        if not aplugins:
            return

        # Restore activation states from checkpoint
        if initsoln and (sd := initsoln.state.get('plugins/activated')) is not None:
            lookup = {r['name'].decode(): r['active'] for r in sd}
            for p in aplugins:
                if (v := lookup.get(p.sprefix)) is not None:
                    p.trigger_activated = v

        # Register serialisation
        _, rank, root = get_comm_rank_root()

        def datafn():
            data = [(p.sprefix, p.trigger_activated) for p in aplugins]
            n = max(len(p.sprefix) for p in aplugins)
            return np.array(data, dtype=[('name', f'S{n}'), ('active', '?')])

        self.serialiser.register('plugins/activated',
                                 datafn if rank == root else None)

    def _start_plugins(self):
        # When restarting just start the plugins without running them
        if self.isrestart:
            for plugin in self.plugins:
                if plugin.enabled and self._plugin_should_run(plugin):
                    self._start_plugin(plugin)
        else:
            self._run_plugins()

    def _start_plugin(self, plugin):
        # Start each plugin at most once
        if plugin not in self._started_plugins:
            self._started_plugins.add(plugin)
            plugin.start(self)

    def _run_plugins(self):
        wtimes = self._plugin_wtimes

        self.backend.wait()

        # Advance any boundary condition controller state
        self.system.bc_advance(self)

        # Evaluate trigger conditions
        if self.triggers:
            self.triggers.evaluate(self)

        # Fire off the plugins and tally up the runtime
        for plugin in self.plugins:
            # Skip disabled plugins
            if not plugin.enabled:
                continue

            tstart = time.perf_counter()
            tcommon = wtimes['common', None]

            # Handle trigger actions independently of normal scheduling
            for action, cond in plugin.trigger_binds.items():
                if cond():
                    plugin.trigger_for(self, action)

            # Normal scheduling
            if self._plugin_should_run(plugin):
                # Ensure the plugin has been started
                self._start_plugin(plugin)

                plugin(self)

            tend = time.perf_counter()
            dt = tend - tstart - wtimes['common', None] + tcommon

            wtimes[plugin.name, plugin.suffix] += dt

        # Update the progress bar
        self.progress(self.tcurr)

        # Abort if plugins request it
        self._check_abort()

    def _plugin_should_run(self, plugin):
        # Trigger scheduling
        if plugin.trigger_cond:
            active = plugin.trigger_cond()

            # Gate mode
            if plugin.trigger_action == 'gate':
                return active

            # Activate mode; latch on first activation
            if active:
                plugin.trigger_activated = True

            if not plugin.trigger_activated:
                return False

        # Steps/dt-out scheduling
        return not plugin.nsteps or self.nacptsteps % plugin.nsteps == 0

    def _finalise_plugins(self):
        for plugin in self.plugins:
            plugin.finalise(self)

    def call_plugin_dt(self, tstart, dt):
        ta = self.tlist
        tbegin = tstart if tstart > self.tcurr else self.tcurr
        tb = deque(np.arange(tbegin, self.tend, dt).tolist())

        self.tlist = tlist = deque()

        # Merge the current and new time lists
        while ta and tb:
            t = ta.popleft() if ta[0] < tb[0] else tb.popleft()
            if not tlist or t - tlist[-1] > self.dtmin:
                tlist.append(t)

        for t in it.chain(ta, tb):
            if not tlist or t - tlist[-1] > self.dtmin:
                tlist.append(t)

    def invalidate_rhs(self):
        self._curr_grad_soln = None
        self._curr_dt_soln = None
        self._grads_current = False

    def _invalidate_caches(self):
        self._curr_soln = None
        self._curr_grad_soln = None
        self._curr_dt_soln = None
        self._grads_current = False

    def compute_grads(self):
        if not self._grads_current:
            self.system.compute_grads(self.tcurr, self.idxcurr)
            self._grads_current = True

    def _advance_time(self, dt):
        # Kahan compensated summation to avoid accumulation error
        y = dt - self._tcurr_comp
        t = self.tcurr + y
        self._tcurr_comp = (t - self.tcurr) - y
        self.tcurr = t

    def _clamp_dt(self, dt_want, t):
        remaining = t - self.tcurr
        nsteps = -(-remaining // dt_want)

        if nsteps > self._dt_lookhead:
            return dt_want
        else:
            return max(remaining / nsteps, self.dtmin)

    def step(self, t, dt):
        pass

    def _timed_step(self, t, dt):
        comm, _, _ = get_comm_rank_root()
        tstart = time.perf_counter() - self.backend.kernel_setup_wtime

        with self.backend.region('step'):
            idxs = self.step(t, dt)
            self.backend.wait()

        # Compute the wall time
        wtime = time.perf_counter() - self.backend.kernel_setup_wtime - tstart
        wtime = scal_coll(comm.Allreduce, wtime, op=mpi.MAX)

        return idxs, wtime

    def advance_to(self, t):
        pass

    def run(self):
        self._setup_progress()
        self.progress.start(self.tend, start=self.tstart, curr=self.tcurr)

        for t in self.tlist:
            self.advance_to(t)

        self._finalise_plugins()

    @property
    def nsteps(self):
        return self.nacptsteps + self.nrjctsteps

    def collect_stats(self, stats):
        wtime = time.perf_counter() - self._wstart

        # Simulation and wall clock times
        stats.set('solver-time-integrator', 'tcurr', self.tcurr)
        stats.set('solver-time-integrator', 'wall-time', wtime)

        # Plugin wall clock times
        for (pname, psuffix), t in self._plugin_wtimes.items():
            k = f'plugin-wall-time-{pname}'
            if psuffix:
                k += f'-{psuffix}'

            stats.set('solver-time-integrator', k, t)

        # Kernel setup wall clock time
        stats.set('solver-time-integrator', 'kernel-setup-wall-time',
                  self.backend.kernel_setup_wtime)

        # Step and function evaluation counts
        stats.set('solver-time-integrator', 'nsteps', self.nsteps)
        stats.set('solver-time-integrator', 'nacptsteps', self.nacptsteps)
        stats.set('solver-time-integrator', 'nrjctsteps', self.nrjctsteps)
        stats.set('solver-time-integrator', 'nrhsevals', self.nrhsevals)
        stats.set('solver-time-integrator', 'rhs-gdof/s',
                  self.gndofs * self.nrhsevals / wtime)

        # MPI wait times
        if self.cfg.getbool('backend', 'collect-wait-times', False):
            comm, _, _ = get_comm_rank_root()

            wait_times = comm.allgather(self.system.rhs_wait_times())
            for i, ms in enumerate(zip(*wait_times)):
                for j, k in enumerate(['mean', 'stdev', 'median']):
                    stats.set('backend-wait-times', f'rhs-graph-{i}-{k}',
                              ','.join(f'{v[j]:.3g}' for v in ms))

        # Backend memory
        comm, _, _ = get_comm_rank_root()
        mem_info = comm.allgather(self.backend.memory_info())
        stats.set('backend-memory', 'current',
                  ','.join(str(m.current) for m in mem_info))
        stats.set('backend-memory', 'peak',
                  ','.join(str(m.peak) for m in mem_info))

    @property
    def cfgmeta(self):
        cfg = self.cfg.tostr()

        # Build config chain
        n = len(self.prevcfgs)
        ret = dict(self.prevcfgs, config=cfg)

        # Add current config to chain if it differs from the previous one
        if n == 0 or cfg != ret[f'config-{n - 1}']:
            ret[f'config-{n}'] = cfg

        return ret

    def _check_abort(self):
        comm, _, _ = get_comm_rank_root()

        if scal_coll(comm.Allreduce, int(self._abort), op=mpi.LOR):
            self._finalise_plugins()

            reason = self._abort_reason
            sys.exit(comm.allreduce(reason, op=lambda x, y: x or y))

    def _get_gndofs(self):
        comm, _, _ = get_comm_rank_root()

        # Get the number of degrees of freedom in this partition
        ndofs = sum(self.system.ele_ndofs)

        # Sum to get the global number over all partitions
        return scal_coll(comm.Allreduce, ndofs)

    @memoize
    def _get_add_kerns(self, *rs, in_scale=(), in_scale_idxs=(),
                       out_scale=()):
        kerns = []
        tplargs = dict(ncola=self.system.nvars, nv=len(rs),
                       in_scale=in_scale, in_scale_idxs=in_scale_idxs,
                       out_scale=out_scale)

        shapes, banks = self.system.ele_shapes.values(), self.system.ele_banks
        for (nupts, _, neles), em in zip(shapes, banks):
            # Pass one operand and one coefficient per register
            args = {f'x{i}': em[r] for i, r in enumerate(rs)}
            args |= {f'a{i}': 0.0 for i in range(len(rs))}

            kern = self.backend.kernel('add', tplargs=tplargs,
                                       dims=[nupts, neles], **args)
            kerns.append(kern)

        return kerns

    def _addv(self, consts, regidxs, in_scale=(), in_scale_idxs=(),
              out_scale=()):
        if len(regidxs) != len(set(regidxs)):
            raise ValueError('Duplicate register indices')

        # Get a suitable set of add kernels
        in_s, out_s = tuple(in_scale), tuple(out_scale)
        add = self._get_add_kerns(*regidxs, in_scale=in_s,
                                  in_scale_idxs=in_scale_idxs,
                                  out_scale=out_s)

        # Bind the arguments
        for k in add:
            k.bind(**{f'a{i}': c for i, c in enumerate(consts)})

        self.backend.run_kernels(add)

    def _add(self, *args, in_scale=(), in_scale_idxs=(), out_scale=()):
        self._addv(args[::2], args[1::2], in_scale, in_scale_idxs, out_scale)

    @memoize
    def _get_add_with_comp_kerns(self, out, src, *regidxs):
        # Update the compensated register in-place or write to the output
        rs, inplace = (out, *regidxs), out == src
        comp = set(self._comp_banks) if self.comp_accum else set()
        if src not in comp:
            raise ValueError('Source register has no compensation term')

        # Whether the output register has a compensation term
        ycomp = out in comp

        # Operands which alias the output register and which are compensated
        oidxs = tuple(i for i, r in enumerate(regidxs, 1) if r == out)
        cidxs = tuple(i for i, r in enumerate(regidxs, 1) if r in comp)

        kerns = []
        tplargs = dict(ncola=self.system.nvars, nv=len(rs), inplace=inplace,
                       ycomp=ycomp, oidxs=oidxs, cidxs=cidxs)

        shapes, banks = self.system.ele_shapes.values(), self.system.ele_banks
        for (nupts, _, neles), em, cm in zip(shapes, banks, self._comp):
            # Pass the output and the weights
            args = {'x0': em[out]} | {f'a{i}': 0.0 for i in range(1, len(rs))}

            # Pass the operands not aliasing the output and their terms
            for i, r in enumerate(regidxs, 1):
                if r != out:
                    args[f'x{i}'] = em[r]
                    if r in cm:
                        args[f'x{i}c'] = cm[r]

            # Pass the compensation terms and, unless in-place, the register
            if ycomp:
                args['x0c'] = cm[out]
            if not inplace:
                args |= {'u': em[src], 'uc': cm[src]}

            kern = self.backend.kernel('add_with_comp', tplargs=tplargs,
                                       dims=[nupts, neles], **args)
            kerns.append(kern)

        return kerns

    def _add_with_comp(self, out, src, *args):
        # Compensated operands are weighted by their difference from src
        regidxs = args[1::2]
        if len(regidxs) != len(set(regidxs)):
            raise ValueError('Duplicate register indices')
        if src in regidxs:
            raise ValueError('Source register can not be an operand')

        # Get a suitable set of add_with_comp kernels
        add_with_comp = self._get_add_with_comp_kerns(out, src, *regidxs)

        # Bind the arguments
        for k in add_with_comp:
            k.bind(**{f'a{i}': c for i, c in enumerate(args[::2], 1)})

        self.backend.run_kernels(add_with_comp)

    def _addv_nz(self, out_reg, pairs):
        consts, regidxs = [0], [out_reg]
        for c, r in pairs:
            if c:
                consts.append(c)
                regidxs.append(r)

        self._addv(consts, regidxs)

    @cached_property
    def comp_accum(self):
        # Read whether time steps are accumulated with compensation
        comp_accum = self.cfg.getbool('solver-time-integrator',
                                      'compensated-accumulation', False)
        if comp_accum and not self.stepper_has_comp_accum:
            raise ValueError('Stepper does not support compensated '
                             'accumulation')

        return comp_accum

    def _alloc_comp_accum(self):
        # Allocate compensation terms for the registers declared compensated
        banks = self._comp_banks if self.comp_accum else []
        if self.comp_accum and self.idxcurr not in banks:
            raise ValueError('Solution register has no compensation term')

        matrix = self.backend.matrix
        self._comp = [{b: matrix(s, tags={'align'}) for b in banks}
                      for s in self.system.ele_shapes.values()]

    def _size_registers(self):
        pass

    def _size_register(self, reg, n, compensated=False):
        if not reg.dynamic:
            raise ValueError('Only dynamic registers can be sized')

        if not reg.vector and n > 1:
            raise ValueError('Dynamic scalar register must be 0 or 1')

        if reg.vector:
            new_reg = VectorRegister(n=n, rhs=reg.rhs, extent=reg.extent,
                                     compensated=compensated)
        else:
            new_reg = ScalarRegister(n=n, rhs=reg.rhs, extent=reg.extent,
                                     compensated=compensated)

        self._registers[new_reg] = self._registers.pop(reg)

    def _assign_registers(self):
        off = 0
        self._comp_banks = []

        # Allocate register numbers to member variables starting with
        # registers which can be used for RHS evaluations
        for rhs in [True, False]:
            for r, name in self._registers.items():
                if r.rhs == rhs and r.n != 'dyn':
                    if r.vector:
                        v = list(range(off, off + r.n))
                    elif r.n == 1:
                        v = off
                    else:
                        v = None
                    setattr(self, name, v)

                    # Record the banks of registers declared compensated
                    if r.compensated:
                        self._comp_banks += range(off, off + r.n)

                    off += r.n

    @property
    def _nregs(self):
        def nregs(rhs):
            return sum(r.n for r in self._registers
                       if r.rhs == rhs and r.n != 'dyn')

        return nregs(True), nregs(False)
