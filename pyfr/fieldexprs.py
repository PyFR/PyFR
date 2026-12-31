import math
import re

from pyfr.exprs import Tangent
from pyfr.inifile import process_expr


class FieldExprs:
    def __init__(self, elementscls, ndims, cfg):
        c = cfg.items_as('constants', float)

        self.ndims = ndims
        self.privars = elementscls.privars(ndims, cfg)
        self.state = elementscls.state(cfg)

        # Give state quantities precedence over constants of the same name
        self.consts = {k: v for k, v in c.items() if k not in self.state}
        self.aux = elementscls.auxvars(ndims, cfg)

    def lower(self, expr):
        # Substitute constants and expand auxiliary variables
        return process_expr(expr, self.consts | self.aux)

    def tplargs(self, exprs):
        privars, ndims = self.privars, self.ndims
        words = set(re.findall(r'\w+', ' '.join(exprs)))

        # Map primitive variables, gradients, and coordinates to C arrays
        subs = {v: f'pri[{i}]' for i, v in enumerate(privars)}
        for i, v in enumerate(privars):
            for j, d in enumerate('xyz'[:ndims]):
                subs[f'grad_{v}_{d}'] = f'grad_pri[{i}][{j}]'
        for d, c in enumerate('xyz'[:ndims]):
            subs[c] = f'ploc[{d}]'

        subs['pi'] = str(math.pi)

        # Assign kernel array indices only to the requested state values
        state = [v for v in self.state if v in words]
        svars = {v: f'state[{i}]' for i, v in enumerate(state)}

        # Request a gradient if any of its components occurs in an expression
        gnames = {v: [f'grad_{v}_{d}' for d in 'xyz'[:ndims]]
                  for v in self.state}
        grads = [v for v, names in gnames.items() if words.intersection(names)]

        # Index gradients separately from the state values
        gvars = {v: f'grad_state[{i}]' for i, v in enumerate(grads)}
        for v, g in gvars.items():
            subs |= {n: f'{g}[{j}]' for j, n in enumerate(gnames[v])}

        # Replace whole names in one pass to leave array accesses intact
        subs |= svars
        p = '|'.join(re.escape(k) for k in subs)
        cexprs = [re.sub(rf'\b({p})\b', lambda m: subs[m[1]], e)
                  for e in exprs]

        return {'exprs': cexprs, 'svars': svars, 'gvars': gvars}

    def state_fields(self, names):
        privars, state, fns = self.privars, self.state, {}

        # Collect the inputs needed to evaluate each requested state field
        for n in names:
            grad = re.fullmatch(r'grad_(\w+)_([xyz])', n)

            # Evaluate a state quantity from the primitive variables
            if n in state:
                fns[n] = state[n], [privars]
            # Pair each primitive with its derivative in the chosen direction
            elif grad and grad[1] in state:
                dvars = [f'grad_{v}_{grad[2]}' for v in privars]

                # Apply the chain rule to the state function
                tan = Tangent(state[grad[1]], len(privars))
                fns[n] = tan, [privars, dvars]

        def evaluate(fields):
            # Pass values and any derivatives in primitive variable order
            return {n: fn(*[[fields[v] for v in vs] for vs in args])
                    for n, (fn, args) in fns.items()}

        return evaluate
