from collections import defaultdict
import inspect
import itertools as it
import re
import statistics

from pyfr.backends.base import NullKernel
from pyfr.cache import memoize
from pyfr.mpiutil import autofree, get_comm_rank_root, mpi
from pyfr.shapes import BaseShape
from pyfr.solvers.base.inters import field_mapping
from pyfr.util import subclasses


class BaseSystem:
    elementscls = None
    intinterscls = None
    mpiinterscls = None
    bbcinterscls = None

    # Nonce sequence
    _nonce_seq = it.count()

    # Extra kernel/MPI providers (overridden by subclasses, e.g., for AV)
    _extra_kern_parts = {}
    _extra_mpi_parts = []

    # Kernels and MPI requests which bring the aux fields up to date
    _update_kerns = ()
    _update_mpireqs = ()

    def __init__(self, backend, mesh, initsoln, registers, cfg, serialiser):
        self.backend = backend
        self.mesh = mesh
        self.cfg = cfg

        # Conservative and physical variable names
        convars = self.elementscls.convars(mesh.ndims, cfg)
        privars = self.elementscls.privars(mesh.ndims, cfg)

        # Validate the constants block
        for c in cfg.items('constants'):
            if c in convars or c in privars:
                raise ValueError(f'Invalid variable {c!r} in [constants]')

        # Save the number of dimensions and field variables
        self.ndims = mesh.ndims
        self.nvars = len(convars)

        # Register any common macros provided by the elements class
        self.defs = backend.pointwise.make_defs()
        for name, args in self.elementscls.macros(mesh.ndims, cfg).items():
            self.defs.macro(name, *args)

        # Pass the constants these refer to as scalar kernel arguments
        for name, value in self.elementscls.externs(cfg).items():
            self.defs.extern(name, 'scalar fpdtype_t', value=value)

        # Obtain a nonce to uniquely identify this system
        self.nonce = nonce = str(next(self._nonce_seq))

        # Read the initial condition expressions of a new run
        if initsoln:
            self._ic_exprs = {}
        else:
            self._ic_exprs = {v: cfg.getexpr('soln-ics', v) for v in privars}

        # Track how plugins have rewritten them
        self._ic_rexprs = {}

        # Load the elements
        eles, elemap, ics = self._load_eles(mesh, initsoln, nonce)
        backend.commit()

        # Retain the element map; this may be deleted by clients
        self.ele_map = elemap

        # Get the types, num DOFs and shapes of the elements
        self.ele_types = list(elemap)
        self.ele_ndofs = [e.neles*e.nupts*e.nvars for e in eles]
        self.ele_shapes = {etype: (e.nupts, e.nvars, e.neles)
                           for etype, e in elemap.items()}

        # Get all the solution point locations for the elements
        self.ele_ploc_upts = [e.ploc_at_np('upts') for e in eles]

        # Expose the gradient banks if the system has solution gradients
        if self.elementscls.has_grad_soln:
            self.eles_vect_upts = [e._grad_upts for e in eles]
        else:
            self.eles_vect_upts = None

        # Allocate register banks (RHS first, then non-RHS)
        self._alloc_register_banks(registers, eles, ics)

        # Load the interfaces
        self._int_inters = self._load_int_inters(mesh, elemap)
        self._mpi_inters = self._load_mpi_inters(mesh, elemap)
        bcs = self._load_bc_inters(mesh, elemap, initsoln, serialiser)
        self._bc_inters, self._bc_bindfns, self._bc_advfns = bcs

    def _alloc_register_banks(self, registers, eles, ics):
        self.ele_banks = [[] for _ in eles]
        self.nrhs = 0

        # Allocate RHS banks first (with initial conditions), then non-RHS
        for rhs in [True, False]:
            for r in registers:
                if r.rhs != rhs or r.dynamic or not r.n:
                    continue

                if rhs:
                    self.nrhs += r.n

                for eidx, (ele, ic) in enumerate(zip(eles, ics)):
                    extent = r.extent or f'bank_{id(ele)}'

                    for _ in range(r.n):
                        m = ele.alloc_bank(extent, ic=ic if rhs else None)
                        self.ele_banks[eidx].append(m)

        self.nother = sum(
            r.n for r in registers
            if not r.rhs and not r.dynamic and r.n
        )

    def rewrite_ic_exprs(self, fn):
        # Let the plugin rewrite the expressions of the initial conditions
        rexprs = fn('soln-ics', dict(self._ic_exprs))

        # Ensure each expression is rewritten by at most one plugin
        free = self._ic_exprs.keys() - self._ic_rexprs.keys()
        if bad := rexprs.keys() - free:
            raise ValueError(f'Plugin cannot rewrite option {min(bad)!r} '
                             'of [soln-ics]')

        self._ic_rexprs |= rexprs

    def make_field_views(self, field, layout='fpts', bc_layout=None,
                         vshape=()):
        bc_layout = bc_layout or layout
        be, elemap = self.backend, self.ele_map

        # Leave face-granular views in interface order
        def side_perm(i, side, l):
            return Ellipsis if l == 'face' else i.side_perm(side)

        def fmap(side, l, perm=Ellipsis):
            return field_mapping(be, side, field, elemap, l, perm, vshape)

        iint_views = []
        for i in self._int_inters:
            lperm = side_perm(i, i.lhs, layout)
            rperm = side_perm(i, i.rhs, layout)
            lhs = be.view(fmap(i.lhs, layout, lperm))
            rhs = be.view(fmap(i.rhs, layout, rperm))
            iint_views.append((i, lhs, rhs))

        mpi_views = []
        for m in self._mpi_inters:
            lhs = be.xchg_view(fmap(m.lhs, layout))
            rhs = be.xchg_matrix_for_view(lhs)
            mpi_views.append((m, lhs, rhs))

        bc_views = []
        for b in self._bc_inters:
            perm = side_perm(b, b.lhs, bc_layout)
            lhs = be.view(fmap(b.lhs, bc_layout, perm))
            bc_views.append((b, lhs))

        return iint_views, mpi_views, bc_views

    def register_mpi_exchange(self, name, mpi_views, send=None, recv=None):
        be = self.backend
        comm, rank, root = get_comm_rank_root()

        def register(m, lhs, rhs, tag):
            if not send or send(m):
                m.kernels[f'{name}_pack'] = lambda: be.kernel('pack', lhs)
                m.mpireqs[f'{name}_send'] = lambda: lhs.sendreq(
                    comm, m.rhsrank, tag
                )
            if not recv or recv(m):
                m.kernels[f'{name}_unpack'] = lambda: be.kernel('unpack', rhs)
                m.mpireqs[f'{name}_recv'] = lambda: rhs.recvreq(
                    comm, m.rhsrank, tag
                )

        for m, lhs, rhs in mpi_views:
            register(m, lhs, rhs, m.next_mpi_tag())

    def commit(self):
        # Evaluate the initial conditions of a new run
        if self._ic_exprs:
            exprs = self._ic_exprs | self._ic_rexprs

            for eles, eb in zip(self.ele_map.values(), self.ele_banks):
                ics = eles.set_ics_from_cfg(exprs)

                # Write the initial conditions to each of the RHS banks
                for b in eb[:self.nrhs]:
                    b.set(ics)

        # Prepare the kernels and any associated MPI requests
        self._gen_kernels(self.nrhs, self.ele_map.values(), self._int_inters,
                          self._mpi_inters, self._bc_inters)
        self._gen_mpireqs(self._mpi_inters)
        self.backend.commit()

        self.has_src_macros = any(eles.has_src_macros
                                  for eles in self.ele_map.values())

        # Delete the memory-intensive ele_map and interface objects
        del self.ele_map
        del self._int_inters
        del self._mpi_inters

        for b in self._bc_inters:
            del b.elemap

        # Observed input/output bank numbers
        self._rhs_uin_fout = set()

        # Right-hand side evaluation counter
        self.nrhsevals = 0

    def _load_eles(self, mesh, initsoln, nonce):
        shapemap = {b.name: b for b in subclasses(BaseShape, just_leaf=True)}

        # Instantiate the shape classes
        shapes = {etype: shapemap[etype](len(spts), self.cfg)
                  for etype, spts in mesh.spts.items()}

        # Load the elements
        elemap = {etype: self.elementscls(shapes[etype], spts, self.cfg,
                                          mesh.spts_curved[etype])
                  for etype, spts in mesh.spts.items()}

        eles = list(elemap.values())

        # Compute the initial conditions
        if initsoln:
            ics = [ele.set_ics_from_soln(initsoln.data[et], initsoln.config)
                   for et, ele in elemap.items()]
        # Leave those of a new run to be evaluated on commit
        else:
            ics = [None]*len(eles)

        # Allocate these elements on the backend
        for ele in eles:
            ele.set_backend(self.backend, self.defs, nonce)

        return eles, elemap, ics

    def _load_int_inters(self, mesh, elemap):
        cons = [mesh.con, *mesh.pcon.values()]

        return [self.intinterscls(self.backend, *c, elemap, self.cfg)
                for c in cons]

    def _load_mpi_inters(self, mesh, elemap):
        mpi_inters = []
        for p, con in mesh.con_p.items():
            mpiiface = self.mpiinterscls(self.backend, con, p, elemap,
                                         self.cfg)
            mpi_inters.append(mpiiface)

        return mpi_inters

    def _load_bc_inters(self, mesh, elemap, initsoln, serialiser):
        comm, rank, root = get_comm_rank_root()

        # Find the boundary conditions which support the system
        tags = self.elementscls.tags(self.ndims, self.cfg)
        bccls = subclasses(self.bbcinterscls, just_leaf=True)
        bcmap = {b.type: b for b in bccls
                 if all(re.fullmatch(p, tags[t]) for t, p in b.when.items())}
        bc_inters, bc_bindfns, bc_advfns = [], {}, {}

        prevcfg = initsoln.config if initsoln else None

        # Map each boundary onto its governing section
        bcsects = mesh.bc_sections(self.cfg)

        # Determine the active sections, in codec order
        sects = []
        for c in mesh.codec:
            if not c.startswith('bc/'):
                continue

            # Unclaimed boundaries fall back to their nominal section,
            # with the resulting error coming from the config lookup
            bname = c.removeprefix('bc/')
            sect = bcsects.get(bname, f'soln-bcs-{bname}')
            if sect not in sects:
                sects.append(sect)

        # Iterate over the boundary conditions
        for cfgsect in sects:
            # Name the constituent boundaries
            sname = cfgsect.removeprefix('soln-bcs-')

            # Fuse the boundaries
            con = mesh.bcon_for(sname)

            # Construct an MPI communicator for this BC
            localbc = con is not None
            bccomm = autofree(comm.Split(1 if localbc else mpi.UNDEFINED))

            # Get the class
            bcclass = bcmap[self.cfg.get(cfgsect, 'type')]

            # Serialised state and kernel tags follow suffix
            sdata = initsoln.state.get(f'bcs/{sname}') if initsoln else None

            # If we have this boundary then create an instance
            if localbc:
                bciface = bcclass(self.backend, con, elemap, cfgsect,
                                  self.cfg, bccomm)
                bciface.setup(sdata, prevcfg)
                bc_inters.append(bciface)
            else:
                bciface = None

            # Allow the boundary to return bind and advance callbacks
            bfn, afn = bcclass.hookfns(bciface, mesh, elemap)
            if bfn:
                bc_bindfns[sname] = bfn
            if afn:
                bc_advfns[sname] = afn

            bcclass.serialisefn(bciface, f'bcs/{sname}', serialiser)

        return bc_inters, bc_bindfns, bc_advfns

    def _gen_kernels(self, nregs, eles, iint, mpiint, bcint):
        self._kernels = kernels = defaultdict(list)

        # Helper function to tag the element type/MPI interface
        # associated with a kernel; used for dependency analysis
        self._ktags = {}

        def tag_kern(pname, prov, kern):
            self._ktags[kern] = f'{pname}/{prov.name}'

        provnames = ['eles', 'iint', 'mpiint', 'bcint']
        provlists = [eles, iint, mpiint, bcint]

        for pn, provs in self._extra_kern_parts.items():
            provnames.append(pn)
            provlists.append(provs)

        for pn, provs in zip(provnames, provlists):
            for p in provs:
                for kn, kgetter in p.kernels.items():
                    # Skip private kernels
                    if kn.startswith('_'):
                        continue

                    # See which of the uin/fout banks the kernel depends on
                    kparams = inspect.signature(kgetter).parameters
                    bnames = [b for b in ('uin', 'fout') if b in kparams]

                    # Instantiate the kernel for each combination of banks
                    for bidx in it.product(range(nregs), repeat=len(bnames)):
                        banks = dict(zip(bnames, bidx))
                        key = (f'{pn}/{kn}', banks.get('uin'),
                               banks.get('fout'))

                        kerns = kgetter(**banks)
                        if not isinstance(kerns, list):
                            kerns = [kerns]

                        for kern in kerns:
                            if isinstance(kern, NullKernel):
                                continue

                            kernels[key].append(kern)

                            tag_kern(pn, p, kern)

    def _gen_mpireqs(self, mpiint):
        self._mpireqs = mpireqs = defaultdict(list)

        for m in [*mpiint, *self._extra_mpi_parts]:
            for mn, mgetter in m.mpireqs.items():
                mpireqs[mn].append(mgetter())

    @memoize
    def _get_kernels(self, uinbank, foutbank):
        kernels = defaultdict(list)

        # Filter down the kernels dictionary
        for (kn, ui, fo), k in self._kernels.items():
            # Keep kernels which are indifferent to or match the banks
            if ui in (None, uinbank) and fo in (None, foutbank):
                kernels[kn].extend(k)

        # Handle kernels which have arguments that can be bound at runtime
        binders, bckerns = [], defaultdict(dict)
        for kn, kerns in kernels.items():
            for k in kerns:
                if 't' in k.argnames:
                    binders.append(k.bind)

                if kn.startswith('bcint/'):
                    bcname = self._ktags[k].removeprefix('bcint/')
                    bkname = kn.removeprefix('bcint/')

                    bckerns[bcname][bkname] = k

        return kernels, binders, bckerns

    def _kdeps(self, kdict, kern, *dnames):
        deps = []

        for name in dnames:
            for k in kdict[name]:
                if self._ktags[kern] == self._ktags[k]:
                    deps.append(k)

        return deps

    def _kzip(self, kdict, *names):
        # Map the kernels of each list by element type
        kmaps = [{self._ktags[k]: k for k in kdict[n]} for n in names]

        # Collect the kernels of each element type by name
        for tag in sorted(set().union(*kmaps)):
            yield {n: km[tag] for n, km in zip(names, kmaps) if tag in km}

    def bc_advance(self, intg):
        # Advance any boundary condition controller state
        for fn in self._bc_advfns.values():
            fn(intg)

    def _prepare_kernels(self, t, uinbank, foutbank):
        _, binders, bckerns = self._get_kernels(uinbank, foutbank)

        for b, bfn in self._bc_bindfns.items():
            bfn(self, uinbank, t, bckerns[b])

        for b in binders:
            b(t=t)

    def _rhs_kernels(self, uinbank, foutbank, update_aux):
        allm = self._mpireqs
        allk, *_ = self._get_kernels(uinbank, foutbank)

        if update_aux:
            return allk, allm
        else:
            # Exclude the kernels and MPI requests of the auxiliary update
            ukerns, ureqs = self._update_kerns, self._update_mpireqs
            kerns = {kn: ks for kn, ks in allk.items() if kn not in ukerns}
            reqs = {mn: ms for mn, ms in allm.items() if mn not in ureqs}

            return defaultdict(list, kerns), defaultdict(list, reqs)

    def _rhs_graphs(self, uinbank, foutbank, update_aux=True):
        pass

    def rhs(self, t, uinbank, foutbank, update_aux=True):
        if uinbank >= self.nrhs or foutbank >= self.nrhs:
            raise ValueError('Invalid register numbers')

        self._rhs_uin_fout.add((uinbank, foutbank, update_aux))
        self.nrhsevals += 1

        with self.backend.region('rhs'):
            self._prepare_kernels(t, uinbank, foutbank)

            for graph in self._rhs_graphs(uinbank, foutbank, update_aux):
                self.backend.run_graph(graph)

    def _preproc_graphs(self, uinbank):
        return ()

    def preproc(self, t, uinbank):
        if uinbank >= self.nrhs:
            raise ValueError('Invalid register number')

        self._prepare_kernels(t, uinbank, None)

        for graph in self._preproc_graphs(uinbank):
            self.backend.run_graph(graph)

    def postproc(self, uinbank):
        pass

    def rhs_wait_times(self):
        # Group together timings for graphs which are semantically equivalent
        times = defaultdict(list)
        for banks in self._rhs_uin_fout:
            for i, g in enumerate(self._rhs_graphs(*banks)):
                times[i].extend(g.get_wait_times())

        # Compute the mean and standard deviation
        stats = []
        for t in times.values():
            mean = statistics.mean(t) if t else 0
            stdev = statistics.stdev(t, mean) if len(t) >= 2 else 0
            median = statistics.median(t) if t else 0

            stats.append((mean, stdev, median))

        return stats

    def _compute_grads_graph(self, uinbank):
        raise NotImplementedError(f'Solver {self.name!r} does not compute '
                                  'corrected gradients of the solution')

    def compute_grads(self, t, uinbank):
        if uinbank >= self.nrhs:
            raise ValueError('Invalid register number')

        self._prepare_kernels(t, uinbank, None)

        for graph in self._compute_grads_graph(uinbank):
            self.backend.run_graph(graph)

    def evalsrcmacros(self, uinoutbank):
        kkey = ('eles/evalsrcmacros', uinoutbank, None)

        self.backend.run_kernels(self._kernels[kkey])

    def ele_scal_upts(self, idx):
        return [eb[idx].get() for eb in self.ele_banks]

    def _group(self, g, kerns, subs=[]):
        # Eliminate substitutions associated with non-existent kernels
        subs = [[(kerns[n], a) for n, a in sub if n in kerns] for sub in subs]
        subs = [sub for sub in subs if len(sub) > 1]

        g.group(kerns.values(), subs)
