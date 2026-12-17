from collections import namedtuple

import numpy as np

from pyfr.mpiutil import get_comm_rank_root, mpi, scal_coll
from pyfr.exprs import ExprEvaluator
from pyfr.plugins.common import init_hdf5_series
from pyfr.plugins.mixins import SurfaceRegionMixin
from pyfr.plugins.soln.base import BaseSolnPlugin
from pyfr.quadrules.surface import SurfaceIntegrator
from pyfr.util import expand_braces, first


FWHSurfParams = namedtuple(
    'FWHSurfParams',
    ('eidxs', 'm0', 'nda', 'r_tilde_vec', 'r_star_inv', 'r_star_tilde_vec',
     'delay')
)


class FWHIntegrator(SurfaceIntegrator):
    def __init__(self, cfg, cfgsect, ndims, obsv_pts, qinf, elemap, con):
        super().__init__(cfg, cfgsect, elemap, con)

        self.ndims, self.obsv_pts, self.qinf = ndims, obsv_pts, qinf

        Minf = np.linalg.norm(self.qinf['M'])
        if Minf >= 1:
            raise ValueError('FWH farfield Mach number greater than 1')

        self.surf = {}
        for etype, fidx in self.eidxs:
            eidxs = self.eidxs[etype, fidx]
            m0 = self.m0[etype, fidx]
            qwts = self.qwts[etype, fidx]
            norms = self.norms[etype, fidx]
            locs = self.locs[etype, fidx]

            nda = (qwts[None, :, None]*norms).reshape(ndims, -1)
            spts = locs.reshape(ndims, -1).T
            dist = self._distances(spts, Minf)

            self.surf[etype, fidx] = FWHSurfParams(eidxs, m0, nda, *dist)

    def _distances(self, surf_pts, Minf):
        gamma_inv = (1 - Minf**2)**0.5
        gamma = 1 / gamma_inv

        r_o = self.obsv_pts[None] - surf_pts[:, None]
        d = np.linalg.norm(r_o, axis=-1)

        if d.min() < 1e-8*d.max():
            raise ValueError('FWH observer point lies on the surface')

        r_o_hat = r_o / d[..., None]

        m_r = r_o_hat @ self.qinf['M']

        r_star_vec = r_o*np.hypot(gamma_inv, m_r)[..., None]
        r_star_inv = 1 / np.linalg.norm(r_star_vec, axis=-1)

        r_grad_fac = (np.einsum('ij,k->ijk', m_r, self.qinf['M'])
                      + r_o_hat*gamma_inv**2)
        r_snorm = r_star_inv*d

        r_star_tilde_vec = r_snorm[..., None]*r_grad_fac
        r_tilde_vec = (r_star_tilde_vec - self.qinf['M'])*gamma**2
        delay = (1 / r_star_inv - d*m_r)*(gamma**2 / self.qinf['c'])

        return r_tilde_vec, r_star_inv, r_star_tilde_vec, delay


class FWHPlugin(SurfaceRegionMixin, BaseSolnPlugin):
    name = 'fwh'
    when = {'system': 'euler|navier-stokes', 'ndims': '3'}

    def __init__(self, intg, cfgsect, suffix=None, *args, **kwargs):
        super().__init__(intg, cfgsect, suffix)
        comm, rank, root = get_comm_rank_root()

        ecls = self.elementscls = intg.system.elementscls
        self._con_to_pri = ecls.con_to_pri(self.ndims, self.cfg)
        self._diff_con_to_pri = ecls.diff_con_to_pri(self.ndims, self.cfg)

        self.dt = self.cfg.getfloat(cfgsect, 'dt')
        obsv_pts = np.atleast_2d(self.cfg.getliteral(cfgsect, 'observer-pts'))
        self.nobvs = len(obsv_pts)

        # Far field conditions
        privars = first(intg.system.ele_map.values()).privars
        self._vidx = [x in 'uvw' for x in privars]
        self._pidx = privars.index('p')
        self.consts = self.cfg.items_as('constants', float)

        exprs = [self.cfg.getexpr(cfgsect, k) for k in privars]
        qinf = dict(zip(privars, ExprEvaluator(exprs)(self.consts)))
        self.uinf = np.array([[qinf[k]] for k in 'uvw'[:self.ndims]])

        # Take the far field speed of sound from the equation of state
        csnd = self.elementscls.state(self.cfg)['csnd']
        qinf['c'] = csnd([qinf[k] for k in privars])

        qinf['M'] = np.array([qinf[k] / qinf['c'] for k in 'uvw'[:self.ndims]])

        # Solid boundary surfaces require the wall boundary treatment
        sname = self.cfg.get(cfgsect, 'surface')
        if sname.startswith('bc/'):
            bcsects = intg.system.mesh.bc_sections(self.cfg)
            bnames = set(expand_braces(sname[3:]))

            if missing := sorted(bnames - bcsects.keys()):
                raise ValueError(f'Surface {sname} references invalid '
                                 f'boundaries: {missing}')

            bctypes = {self.cfg.get(bcsects[b], 'type') for b in bnames}
            is_wall = {'wall' in t for t in bctypes}

            # Check for malformed boundary groups
            if len(is_wall) > 1:
                raise ValueError(f'Surface {sname} mixes wall and '
                                 f'non-wall boundaries: {sorted(bctypes)}')

            self._is_wall = first(is_wall)
            exclbcs = ()
        else:
            self._is_wall = False
            exclbcs = intg.system.mesh.bcon.keys()

        # Initialise surface data
        ele_map = intg.system.ele_map
        self.emap = {k: i for i, k in enumerate(ele_map)}
        con, _ = self._surf_region(intg, exclbcs=exclbcs)

        self.fwh_int = FWHIntegrator(self.cfg, cfgsect, self.ndims, obsv_pts,
                                     qinf, ele_map, con)

        # Initialise propagation delays, ring buffer, and restart state
        self._init_delays()
        self._deserialise(intg)
        intg.serialiser.register(self.sprefix, self._serialise)

        # Precompute the steady monopole offset on stationary walls
        o_base = np.zeros(self.nobvs)
        if self._is_wall:
            d_inf = qinf['rho']
            uinf = self.uinf.reshape(-1)
            for param in self.fwh_int.surf.values():
                r_u = param.r_star_inv**2*(param.r_star_tilde_vec @ uinf)
                o_base -= d_inf*(uinf @ param.nda) @ r_u

        self._o_base = np.empty_like(o_base) if rank == root else None
        comm.Reduce(o_base, self._o_base, op=mpi.SUM, root=root)

        # Initialise the HDF5 output dataset
        if rank == root:
            self._h5s = init_hdf5_series(intg, self.cfg, cfgsect, ['p'],
                                         obsv_pts)
            toff = self._h5s.dset.attrs.setdefault('t_offset', self._dt_max)
            if not np.allclose(toff, self._dt_max):
                raise ValueError('Inconsistent FWH observer time offsets')

    def _init_delays(self):
        comm, rank, root = get_comm_rank_root()

        # Global per-observer maximum propagation delay
        self._dt_max = dt_max = np.full(self.nobvs, -np.inf)
        for param in self.fwh_int.surf.values():
            np.maximum(dt_max, param.delay.max(axis=0), out=dt_max)
        comm.Allreduce(mpi.IN_PLACE, dt_max, op=mpi.MAX)

        # Compute per-surface lags relative to dt_max in units of dt
        self._lags = {k: (dt_max - p.delay) / self.dt
                      for k, p in self.fwh_int.surf.items()}
        max_lag = max((v.max() for v in self._lags.values()), default=0.0)
        self._max_lag = scal_coll(comm.Allreduce, max_lag, op=mpi.MAX)

        # Advance-time ring buffer
        self._buf = np.zeros((int(self._max_lag) + 3, self.nobvs))
        self._tbase = self._tprev = self._acc_prev = None
        self._kout = 0

    def _deserialise(self, intg):
        comm, rank, root = get_comm_rank_root()

        sd = intg.initstate.get(self.sprefix)
        if sd is not None and sd['dt_max'].shape == self._dt_max.shape:
            same_cfg = (np.isclose(sd['dt'], self.dt) and
                        np.allclose(sd['dt_max'], self._dt_max))
            if same_cfg and sd['kout'] > 0:
                self._tbase = float(sd['tbase'])
                self._tprev = float(sd['tprev'])
                self._kout = int(sd['kout'])
                sbuf = sd['buf']
                if len(sbuf) > len(self._buf):
                    self._buf = np.zeros((len(sbuf), self.nobvs))
                if rank == root:
                    idx = (np.arange(len(sbuf)) + self._kout) % len(self._buf)
                    self._buf[idx] = sbuf

    def _serialise(self):
        comm, rank, root = get_comm_rank_root()

        # Unwrap the active ring slots in logical bin order
        send = np.roll(self._buf, -self._kout, axis=0)
        recv = np.empty_like(send) if rank == root else None
        comm.Reduce(send, recv, op=mpi.SUM, root=root)

        if rank == root:
            tbase = float('nan') if self._tbase is None else self._tbase
            tprev = float('nan') if self._tprev is None else self._tprev
            dtype = np.dtype([
                ('tbase', float), ('tprev', float), ('kout', np.int64),
                ('dt', float), ('dt_max', float, (self.nobvs,)),
                ('buf', float, recv.shape)
            ])
            return np.array(
                (tbase, tprev, self._kout, self.dt, self._dt_max, recv),
                dtype=dtype
            )

    def _ensure_buf(self, k_max):
        nbuf = len(self._buf)
        if (need := k_max - self._kout + 1) > nbuf:
            new = np.zeros((max(need, 2*nbuf), self.nobvs))
            idx = (np.arange(nbuf) + self._kout) % len(new)
            new[idx] = np.roll(self._buf, -self._kout, axis=0)
            self._buf = new

    def _fwh_sample(self, intg):
        accs = {}
        ci = 1 / self.fwh_int.qinf['c']
        d_inf = self.fwh_int.qinf['rho']
        p_inf = self.fwh_int.qinf['p']

        # Query dt_soln to prevent MPI deadlock
        dt_soln = intg.dt_soln

        # Evaluate FWH integrand on each surface part
        for (etype, fidx), param in self.fwh_int.surf.items():
            soln = intg.soln[self.emap[etype]][..., param.eidxs]
            soln_t = dt_soln[self.emap[etype]][..., param.eidxs]

            s = param.m0 @ soln.transpose(1, 0, 2)
            s_t = param.m0 @ soln_t.transpose(1, 0, 2)

            pris = self._con_to_pri(s)
            pris = np.reshape(pris, (self.nvars, -1))

            # Time derivatives
            pris_t = self._diff_con_to_pri(s, s_t)
            pris_t = np.reshape(pris_t, (self.nvars, -1))

            p = pris[self._pidx] - p_inf
            p_t = pris_t[self._pidx]

            if self._is_wall:
                acc = 0.0

                # Dipole (wall normal opposes element normal)
                f = -p*param.nda
                f_t = -p_t*param.nda
            else:
                u = pris[self._vidx] - self.uinf
                d_tot = d_inf + p*ci**2

                mom = d_tot*(u + self.uinf)
                drift = -d_inf*self.uinf

                u_t = pris_t[self._vidx]
                d_tot_t = p_t*ci**2
                mom_t = d_tot_t*(u + self.uinf) + d_tot*u_t
                mom_t_n = np.sum(param.nda*mom_t, axis=0, keepdims=True)

                # Monopole
                q = np.sum(param.nda*(mom + drift), axis=0, keepdims=True).T
                q_t = mom_t_n.T
                acc = 1 - param.r_tilde_vec @ self.fwh_int.qinf['M']
                acc *= q_t*param.r_star_inv
                acc -= q*param.r_star_inv**2*(
                    param.r_star_tilde_vec @ self.uinf.reshape(-1)
                )

                # Dipole
                mom_n = np.sum(param.nda*mom, axis=0, keepdims=True)
                f = mom_n*u + p*param.nda
                f_t = mom_t_n*u + mom_n*u_t + p_t*param.nda

            acc += ci*param.r_star_inv*np.einsum('ki,ijk->ij', f_t,
                                                 param.r_tilde_vec)
            acc += param.r_star_inv**2*np.einsum('ki,ijk->ij', f,
                                                 param.r_star_tilde_vec)

            accs[etype, fidx] = acc

        return accs

    def _accumulate(self, t0, t1, accs0, accs1):
        ds = (t1 - t0) / self.dt
        s0_base = (t0 - self._tbase) / self.dt
        s1_base = (t1 - self._tbase) / self.dt

        # Grow the ring buffer if a large step spans more than nbuf bins
        self._ensure_buf(int(s1_base))

        nbuf = len(self._buf)
        jidx = np.arange(self.nobvs)
        for k, acc1 in accs1.items():
            lag = self._lags[k]
            s0, s1 = s0_base - lag, s1_base - lag
            acc0 = accs0[k]

            k_lo = np.maximum(self._kout, s0.astype(int) + 1)
            k_hi = s1.astype(int)

            jfull = np.broadcast_to(jidx, acc1.shape)
            for dk in range((k_hi - k_lo).max() + 1):
                kb = k_lo + dk
                m = kb <= k_hi
                a = (kb[m] - s0[m]) / ds
                v = (1 - a)*acc0[m] + a*acc1[m]
                idx = (kb[m] % nbuf)*self.nobvs + jfull[m]
                bins = np.bincount(idx, weights=v, minlength=self._buf.size)
                self._buf += bins.reshape(self._buf.shape)

    def _write(self, tcurr):
        comm, rank, root = get_comm_rank_root()

        k_ready = int((tcurr - self._tbase) / self.dt - self._max_lag)
        if k_ready >= self._kout:
            ks = np.arange(self._kout, k_ready + 1)
            rows = ks % len(self._buf)

            send = self._buf[rows]
            recv = np.empty_like(send) if rank == root else None
            comm.Reduce(send, recv, op=mpi.SUM, root=root)

            self._buf[rows] = 0.0
            self._kout = k_ready + 1

            if rank == root:
                recv = (recv + self._o_base) / (4*np.pi)
                for k, row in zip(ks, recv):
                    self._h5s((self._tbase + k*self.dt, row[:, None]))

    def __call__(self, intg):
        tcurr = intg.tcurr
        ready = (self._acc_prev is None or
                 tcurr - self.dt >= self._tprev - self.tol)
        if ready:
            accs = self._fwh_sample(intg)

            if self._tprev is None:
                self._tbase = tcurr
                self._kout = 1
            elif self._acc_prev is not None or tcurr > self._tprev + self.tol:
                accs0 = accs if self._acc_prev is None else self._acc_prev
                self._accumulate(self._tprev, tcurr, accs0, accs)
                self._write(tcurr)

            self._tprev = tcurr
            self._acc_prev = accs
