from collections import defaultdict, namedtuple
from functools import partial
import itertools as it

import numpy as np

from pyfr.bases import get_basis
from pyfr.cache import memoize
from pyfr.metrics import MeshMetrics
from pyfr.mpiutil import (DistributedDirectory, first_coll,
                          get_comm_rank_root, mpi)
from pyfr.nputil import zip_chunks
from pyfr.quadrules import get_quadrule
from pyfr.shapes import BaseShape, apply_op, proj_pts
from pyfr.subdiv import get_subdiv
from pyfr.util import first, subclass_where, subclasses


KindGlobal = namedtuple('KindGlobal',
                        'keys defidx nint emap count reducer')
Layout = namedtuple('Layout', 'remap kept koffs boff bidxs')


def _unique_rows(keys):
    n, k = keys.shape
    if k == 1:
        uniq, inv = np.unique(keys.ravel(), return_inverse=True)
        return uniq.reshape(-1, 1), inv

    # Bring identical keys together by sorting on all columns
    order = np.lexsort(keys.T)
    srt = keys[order]

    # Mark the first occurrence of each distinct key
    fmask = np.empty(n, dtype=bool)
    fmask[:1] = True
    fmask[1:] = (srt[1:] != srt[:-1]).any(axis=1)

    # Number the groups from zero and restore the original input order
    inv = np.empty(n, dtype=int)
    inv[order] = np.cumsum(fmask) - 1

    return srt[fmask], inv


class Reducer:
    # FxHash multiplicative-XOR constants (golden ratio and sign-bit mask)
    FX_SEED = np.uint64(0x9E3779B97F4A7C15)
    FX_MASK = np.uint64(0x7FFFFFFFFFFFFFFF)

    def __init__(self, comm, fkeys):
        # Route keys by hash but identify matches using the full keys
        self.dd = DistributedDirectory(comm, self._hash_rows(fkeys))
        _, inv = _unique_rows(self.dd.scatter(fkeys))

        # Bring contributions for the same key together on every scatter
        self.dd.reorder(np.argsort(inv, kind='stable'))

        # Locate the start of each group in the receive buffer
        self.counts = np.bincount(inv)
        self.starts = np.cumsum(self.counts) - self.counts

    def __call__(self, values):
        # Sum the contributions between successive group starts
        rv = self.dd.scatter(values)
        gv = np.add.reduceat(rv, self.starts, axis=0)

        # Send a copy of each total back to every contributor
        return self.dd.gather(np.repeat(gv, self.counts, axis=0))

    @classmethod
    def _hash_rows(cls, keys):
        h = np.zeros(len(keys), dtype=np.uint64)
        for col in keys.view(np.uint64).T:
            h = (h*cls.FX_SEED) ^ col

        return h & cls.FX_MASK


class CleanToGrid:
    # Target number of scalar values per accumulation buffer
    CHUNK_SZ = 2**15

    # Target number of field components to average together
    BATCH_NCOMP = 32

    @staticmethod
    def _entity_pts(kind, entities):
        # Select all points if every entity of this kind is present
        if len(entities) == len(kind.keys):
            return Ellipsis
        # Add the point offsets to the start of each selected entity
        else:
            return (entities[:, None]*kind.nint + np.arange(kind.nint)).ravel()

    def __init__(self, cnodemap, divmap, nsvptsmap, shared):
        self.comm, _, _ = get_comm_rank_root()
        self.cnodemap = cnodemap

        topos, ktypes = {}, set()
        for etype in cnodemap:
            sdiv = get_subdiv(etype, divmap[etype])
            topos[etype] = sdiv.topology(nsvptsmap[etype])
            ktypes.update(topos[etype].kinds)

        # Agree on the entity kinds to process across all ranks
        ktypes = set().union(*self.comm.allgather(ktypes))

        # Identify common entities across element types on this rank
        self.kinds = {kind: self._init_kind(kind, topos, cnodemap, shared)
                      for kind in sorted(ktypes)}

        self.layouts = {etype: self._build_layout(etype, topos[etype])
                        for etype in cnodemap}

    def _init_kind(self, kind, topos, cnodemap, shared):
        evdofs, klist, kinfo = {}, [], None
        for etype, cn in cnodemap.items():
            if kind not in topos[etype].kinds:
                continue

            # Match points using a common orientation for each entity
            keys, fsrc, cpos, nint = topos[etype].canonical_vdofs(kind, cn)
            evdofs[etype] = (keys, fsrc, cpos)
            klist.append(keys)
            kinfo = (nint, keys.shape[1])

        # Obtain the point count and key width from a rank with this kind
        nint, ncols = first_coll(self.comm, kinfo)

        # Assign one index per entity across all local element types
        akeys = np.concatenate(klist or [np.empty((0, ncols), dtype=int)])
        uniq, inv = _unique_rows(akeys)

        # Select entities whose corner nodes are all shared across ranks
        defidx = np.flatnonzero(np.isin(uniq, shared).all(axis=1))

        # Give each entity a block of nint points in canonical order
        emap, off = {}, 0
        for etype, (keys, fsrc, cpos) in evdofs.items():
            ent = inv[off:off + len(keys)]
            emap[etype] = (np.unique(ent), fsrc, ent*nint + cpos)
            off += len(keys)

        # Count elements by dividing the key counts by points per entity
        count = np.bincount(inv, minlength=len(uniq)) // max(nint, 1)

        # Include contributions from other ranks in the counts
        reducer = Reducer(self.comm, uniq[defidx])
        count[defidx] = reducer(count[defidx])

        return KindGlobal(uniq, defidx, nint, emap, count, reducer)

    def _build_layout(self, etype, topo):
        neles, npts = len(self.cnodemap[etype]), topo.npts
        remap = np.empty((npts, neles), dtype=int)
        kept, koffs, off = [], {}, 0

        # Assign one output index to all copies of a point
        for kname, g in self.kinds.items():
            if (kp := g.emap.get(etype)) is None:
                continue

            # Recover the entity and the point's position within it
            entities, fsrc, fdst = kp
            ent, cpos = divmod(fdst, g.nint)

            # Close gaps in the numbering for this element type
            local = np.searchsorted(entities, ent)
            within = local*g.nint + cpos

            # Keep the first source for each point in output order
            ukept, fidx = np.unique(within, return_index=True)
            ksrc = np.empty(len(entities)*g.nint, dtype=int)
            ksrc[ukept] = fsrc[fidx]

            # Map every source to its point in this kind's output slice
            remap.ravel()[fsrc] = off + within
            kept.append(ksrc)
            koffs[kname] = slice(off, off := off + len(ksrc))

        # Append each interior point once for every element
        bidxs = topo.body_idxs
        bpos = (bidxs[:, None]*neles + np.arange(neles)).ravel()
        remap[bidxs] = off + np.arange(bpos.size).reshape(-1, neles)
        kept.append(bpos)

        # Index the output connectivity by element and then by point
        return Layout(np.ascontiguousarray(remap.T), np.concatenate(kept),
                      koffs, off, bidxs)

    @memoize
    def _scatter_plan(self, kname):
        # Group destination points by the number of contributions
        g = self.kinds[kname]

        npts, plan = len(g.keys)*g.nint, {}
        for etype, (_, fsrc, fdst) in g.emap.items():
            # Group the source points by destination
            counts = np.bincount(fdst, minlength=npts)
            sfsrc = fsrc[np.argsort(fdst, kind='stable')]

            # Locate each destination's first source in the sorted list
            starts = np.cumsum(counts) - counts

            plan[etype] = blocks = []
            for nfan in np.unique(counts):
                if nfan == 0:
                    continue

                # Select destinations with exactly nfan contributions
                dstidxs = np.flatnonzero(counts == nfan)

                # Gather nfan consecutive source indices per destination
                srcidxs = sfsrc[starts[dstidxs][:, None] + np.arange(nfan)]

                # Put the destination axis last for chunked gathers
                blocks.append((dstidxs, np.ascontiguousarray(srcidxs.T)))

        return plan

    def _scatter(self, psum, src, blocks, buf, accum):
        csize = buf.shape[1]

        for dstidxs, srcidxs in blocks:
            for dst, idxs in zip_chunks(csize, dstidxs, srcidxs, axis=-1):
                # Initialise each sum with the first contribution
                head, *tail = idxs
                acc, tmp = buf[:, :len(dst)]
                np.take(src, head, axis=0, out=acc, mode='clip')

                # Gather the remaining contributions into the spare buffer
                for idx in tail:
                    np.take(src, idx, axis=0, out=tmp, mode='clip')
                    acc += tmp

                if accum:
                    psum[dst] += acc
                else:
                    psum[dst] = acc

    def select(self, etype, values):
        # Select one representative value per point without averaging
        flat = values.reshape(-1, *values.shape[2:])
        return flat[self.layouts[etype].kept]

    def average(self, fields, ncomp, dtype):
        # Index each source as point*neles + element
        vdofvals = {etype: vals.reshape(-1, ncomp)
                    for etype, vals in fields.items()}

        # Limit the storage for partial sums and incoming contributions
        csize = max(1, self.CHUNK_SZ // ncomp)
        buf = np.empty((2, csize, ncomp), dtype=dtype)

        out = {et: np.empty((len(self.layouts[et].kept), ncomp), dtype=dtype)
               for et in fields}
        for kname, g in self.kinds.items():
            psum = np.zeros((len(g.keys)*g.nint, ncomp), dtype=dtype)
            plan = self._scatter_plan(kname)

            # Allow non-finite values from guarded ratios to propagate
            with np.errstate(invalid='ignore'):
                # Accumulate contributions across local element types
                for i, etype in enumerate(g.emap):
                    self._scatter(psum, vdofvals[etype], plan[etype], buf,
                                  accum=i > 0)

                # Exchange all points of each shared entity as one block
                pts = self._entity_pts(g, g.defidx)
                vals = psum[pts].reshape(len(g.defidx), g.nint, ncomp)
                psum[pts] = g.reducer(vals).reshape(-1, ncomp)

                # Divide all points and components by their entity's count
                pv = psum.reshape(len(g.keys), g.nint, ncomp)
                pv /= g.count[:, None, None]

            # Extract each element type's slice of the averaged values
            for etype, (entities, _, _) in g.emap.items():
                kslice = self.layouts[etype].koffs[kname]
                out[etype][kslice] = psum[self._entity_pts(g, entities)]

        # Copy interior values without averaging
        for etype, vals in fields.items():
            lay = self.layouts[etype]
            if len(lay.bidxs) and len(vals):
                out[etype][lay.boff:] = vals[lay.bidxs].reshape(-1, ncomp)

        return out

    def average_items(self, items):
        # Agree on the component count of each item across ranks
        widths = [max((a.shape[2] for a in ef.values()), default=1)
                  for ef, _ in items]
        ncomps = np.array(widths, dtype=int)
        self.comm.Allreduce(mpi.IN_PLACE, ncomps, op=mpi.MAX)

        # Batch fields of the same type without splitting a field
        batches = defaultdict(list)
        for i, ((_, dt), w) in enumerate(zip(items, ncomps)):
            grp = batches[np.dtype(dt).type]
            if not grp or ncomps[grp[-1]].sum() + w > self.BATCH_NCOMP:
                grp.append([])

            grp[-1].append(i)

        # Average each batch and restore the original field order
        out = [None]*len(items)
        for dt, grp in batches.items():
            for ids in grp:
                # Mark the component boundaries between fields
                offs = list(it.accumulate(ncomps[ids], initial=0))
                efs = [items[i][0] for i in ids]

                # Concatenate the batch's items along the component axis
                bef = {}
                for et in efs[0]:
                    parts = [ef[et] for ef in efs]
                    bef[et] = np.concatenate(parts, axis=2, dtype=dt)

                avg = self.average(bef, offs[-1], dt)

                # Recover each field from its slice of the averaged batch
                for i, (a, b) in zip(ids, it.pairwise(offs)):
                    out[i] = {et: v[:, a:b] for et, v in avg.items()}

        return out


class FieldRecovery:
    # Target number of scalar derivatives per chunk
    CHUNK_SZ = 2**21

    def __init__(self, mesh, cfg):
        self.order = p = cfg.getint('solver', 'order')
        self.mesh, self.cfg, self.ndims = mesh, cfg, mesh.ndims

        # Build the metric and interpolation operators for each element type
        self.metrics, self.gops, self.fops = {}, {}, {}
        self.up2n, self.n2up, self.n2g = {}, {}, {}
        cnodemap, divmap, nsvptsmap = {}, {}, {}
        for et in mesh.spts:
            shapecls = subclass_where(BaseShape, name=et)
            shape = shapecls(len(mesh.spts[et]), cfg)
            metrics = MeshMetrics(shape, mesh.spts[et], mesh.spts_curved[et])
            nodes = shapecls.std_ele(p)

            # Stack the derivative matrices by reference direction
            jac = shape.ubasis.jac_nodal_basis_at(shape.upts)
            jacop = jac.swapaxes(1, 2).reshape(-1, shape.nupts)

            # Divide every metric component by the point's Jacobian determinant
            rcpd = metrics.rcpdjac_at('upts')
            jinv = metrics.smat_at('upts')*rcpd[None, :, None, :]

            self.metrics[et] = metrics
            self.gops[et] = (jacop, jinv)

            # Exclude interior nodes from the averaging step
            nbasis = get_basis(et, p, nodes)
            bmask = np.ones(len(nodes), dtype=bool)
            bmask[get_subdiv(et, p).topology(nodes).body_idxs] = False
            bnodes = nodes[bmask]

            # Transfer values to boundary nodes and corrections back
            self.up2n[et] = shape.ubasis.nodal_basis_at(bnodes)
            self.n2up[et] = nbasis.nodal_basis_at(shape.upts)[:, bmask]
            self.n2g[et], self.fops[et] = self._face_ops(shape, bnodes)

            # Identify vertices, edges and faces by their corner nodes
            snodes = mesh.spts_nodes[et]
            cidxs = shapecls.corner_pts_idxs(snodes.shape[1])
            cnodemap[et] = snodes[:, cidxs]
            divmap[et], nsvptsmap[et] = p, bnodes

        shared = np.fromiter(mesh.shared_nodes.by_node, dtype=int)
        self.cleaner = CleanToGrid(cnodemap, divmap, nsvptsmap, shared)

        # Match the averaging indices to the (node, element) field axes
        self.remap = {et: self.cleaner.layouts[et].remap.T.copy()
                      for et in mesh.spts}

    @staticmethod
    def _face_ops(shape, bnodes):
        p, ubasis = shape.order, shape.ubasis
        ou = ubasis.ortho_basis_at(shape.upts)

        # Build surface correction and quadrature operators for each face
        n2g, fops = np.zeros((shape.ndims*shape.nupts, len(bnodes))), []
        for kind, proj, norm in shape.faces:
            # Match each projected face node to the nearest boundary node
            fnodes = subclass_where(BaseShape, name=kind).std_ele(p)
            pfnodes = proj_pts(proj, fnodes)
            fb = np.linalg.norm(bnodes - pfnodes[:, None], axis=2).argmin(1)

            # Integrate products of degree-p basis functions on the face
            qr = get_quadrule(kind, qdeg=max(2*p, 1))
            qpts = proj_pts(proj, qr.pts)

            # Lift the weighted face values to the solution points
            oq = ou.T @ (ubasis.ortho_basis_at(qpts)*qr.wts)

            # Split the lift into components along the reference normal
            q2g = (np.asarray(norm)[:, None, None]*oq).reshape(-1, len(qpts))
            fn2q = get_basis(kind, p, fnodes).nodal_basis_at(qr.pts)

            # Combine the lifts from all faces meeting at each node
            n2g[:, fb] += q2g @ fn2q

            # Retain the face operators for boundary state corrections
            fops.append((qpts, fb, ubasis.nodal_basis_at(qpts), fn2q, q2g))

        return n2g, fops

    def _nodal_deltas(self, fmap):
        # Interpolate fields to the element boundary nodes
        nodal = {}
        for et, f in fmap.items():
            fn = apply_op(self.up2n[et], f)

            # Pack all field axes into (node, element, component) order
            nodal[et] = fn.reshape(len(fn), -1, fn.shape[-1]).swapaxes(1, 2)

        # Obtain the component count and data type even on empty ranks
        ninfo = first(((n.shape[-1], n.dtype) for n in nodal.values()), None)
        ncomp, dtype = first_coll(self.cleaner.comm, ninfo)
        avg = self.cleaner.average(nodal, ncomp, dtype)

        # Gather the mean at each local node and subtract its own value
        out = {}
        for et, f in fmap.items():
            nd = np.take(avg.pop(et), self.remap[et], axis=0) - nodal[et]

            # Restore the original field axes with elements last
            out[et] = nd.swapaxes(1, 2).reshape(-1, *f.shape[1:])

        return out

    def average(self, fmap):
        # Compute the change needed to match the mean at each boundary node
        ndeltas = self._nodal_deltas(fmap)

        # Lift the boundary-node jumps to the solution points
        return {et: f + apply_op(self.n2up[et], ndeltas[et])
                for et, f in fmap.items()}

    def _bc_state_info(self):
        # Nothing to recover when there are no boundary faces
        if not self.mesh.bcon:
            return []

        # Identify boundary conditions that provide a common state
        from pyfr.solvers.base import BaseSystem

        scls = subclass_where(BaseSystem,
                              name=self.cfg.get('solver', 'system'))
        bcmap = {b.type: b
                 for b in subclasses(scls.bbcinterscls, just_leaf=True)}

        info = []
        bcsects = self.mesh.bc_sections(self.cfg)
        for bc, con in self.mesh.bcon.items():
            cfgsect = bcsects[bc]
            bcls = bcmap[self.cfg.get(cfgsect, 'type')]
            if hasattr(bcls, 'common_pri_state'):
                c = bcls.common_consts(self.cfg, cfgsect, self.ndims)
                info.append((con, partial(bcls.common_pri_state, c=c)))

        return info

    def _bc_grad(self, refg, fmap, ndeltas, con, state, vidxs, elementscls):
        for et, fidx, eidxs in con.items():
            qpts, fb, u2q, fn2q, q2g = self.fops[et][fidx]

            # Form the outward unit normal at each face quadrature point
            pn = self.metrics[et].pnorm_at(qpts, fidx)
            pn = pn[:, eidxs].transpose(2, 0, 1)
            nl = pn / np.linalg.norm(pn, axis=0)

            # Interpolate all variable and element pairs to the face
            ul = apply_op(u2q, fmap[et][:, *np.ix_(vidxs, eidxs)])
            ulv = list(ul.swapaxes(0, 1))

            # Evaluate the boundary common state in primitive variables
            if elementscls:
                con_to_pri = elementscls.con_to_pri(self.ndims, self.cfg)
                pri_to_con = elementscls.pri_to_con(self.ndims, self.cfg)
                urv = pri_to_con(state(con_to_pri(ulv), nl))
            else:
                urv = state(ulv, nl)

            # Interpolate the nodal jump to the face quadrature points
            nd = apply_op(fn2q, ndeltas[et][np.ix_(fb, vidxs, eidxs)])
            ur = np.stack(urv, axis=1).astype(ul.dtype, copy=False)

            # Subtract the jump already applied by the nodal correction
            dg = apply_op(q2g, ur - ul - nd)
            dg = dg.reshape(self.ndims, -1, *ur.shape[1:])

            # Correct only the variables supplied by the boundary state
            refg[et][:, :, *np.ix_(vidxs, eidxs)] += dg

    def grad_corrected(self, fmap, vidxs=(), elementscls=None):
        # Compute the jumps from local to averaged boundary values
        ndeltas = self._nodal_deltas(fmap)

        # Add the lifted jumps to the reference derivatives
        refg = {}
        for et, f in fmap.items():
            rg = apply_op(self.gops[et][0], f)
            rg += apply_op(self.n2g[et], ndeltas[et])
            refg[et] = rg.reshape(self.ndims, *f.shape)

        # Refine the gradients on boundaries with known common states
        if vidxs:
            for con, state in self._bc_state_info():
                self._bc_grad(refg, fmap, ndeltas, con, state, vidxs,
                              elementscls)

        # Sum over reference directions i to get physical derivatives k
        return {et: np.einsum('ijkm,ijlm->jlkm', self.gops[et][1], rg)
                for et, rg in refg.items()}

    def laplacian_of(self, gmap):
        # Average the gradients before taking their divergence
        lap = {}
        for et, g in self.average(gmap).items():
            jacop, jinv = self.gops[et]
            nupts, neles = len(g), g.shape[-1]

            # Differentiate all fields and gradient components together
            gf = g.reshape(nupts, -1, neles)

            # Limit temporary storage for the differentiated gradients
            csize = max(1, self.CHUNK_SZ // (len(jacop)*gf.shape[1]))

            lap[et] = np.empty((nupts, g.shape[1], neles), g.dtype)
            chunks = zip_chunks(csize, lap[et], gf, jinv, axis=-1)

            for lchunk, gchunk, jchunk in chunks:
                # Separate reference derivatives from gradient components
                refg = apply_op(jacop, gchunk)
                refg = refg.reshape(-1, *g.shape[:-1], lchunk.shape[-1])

                # Transform derivatives i and sum the diagonal over k
                np.einsum('ijkm,ijlkm->jlm', jchunk, refg, out=lchunk)

        # Average the Laplacians at shared nodes
        return self.average(lap)

    def grid_spacing(self, et):
        # Divide the reference width by each inverse Jacobian row norm
        hdir = 2 / np.linalg.norm(self.gops[et][1], axis=2)

        # Keep the smallest and largest spacing at each solution point
        return np.stack([hdir.min(axis=0), hdir.max(axis=0)], axis=1)
