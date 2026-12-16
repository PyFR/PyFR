from collections import defaultdict
import operator as op
import re

import numpy as np

from pyfr.dsl import parse_expr
from pyfr.dsl.nodes import Binary, Call, Number, Ternary, Unary, Var


class ExprEvaluator:
    syms = {
        'exp': np.exp, 'log': np.log,
        'sin': np.sin, 'asin': np.arcsin,
        'cos': np.cos, 'acos': np.arccos,
        'tan': np.tan, 'atan': np.arctan, 'atan2': np.arctan2,
        'abs': np.abs, 'pow': np.power, 'sqrt': np.sqrt, 'cbrt': np.cbrt,
        'tanh': np.tanh, 'pi': np.pi,
        'max': np.maximum, 'min': np.minimum, 'copysign': np.copysign
    }

    unops = {'+': op.pos, '-': op.neg}

    binops = {
        '+': op.add, '-': op.sub, '*': op.mul, '/': op.truediv,
        '%': op.mod, '**': np.power,
        '<': op.lt, '<=': op.le, '>': op.gt, '>=': op.ge,
        '&&': np.logical_and, '||': np.logical_or
    }

    def __init__(self, exprs, defs={}, compound=()):
        # Stand in for names which would not otherwise read as one variable
        quoted = {n for n in [*compound, *defs] if not n.isidentifier()}
        quoted = sorted(quoted, key=len, reverse=True)
        self._toks = {n: f'_n{i}' for i, n in enumerate(quoted)}
        self._names = {t: n for n, t in self._toks.items()}

        # Bind the definitions in turn
        env, nodes = {}, {}
        for name, expr in defs.items():
            env[self._toks.get(name, name)] = self._parse(expr, env, nodes)

        # Bind the outputs
        self._outs = [self._parse(expr, env, nodes) for expr in exprs]

        # Find the nodes the outputs depend on, in evaluation order
        live = set(self._outs)
        for (fn, *args), i in reversed(nodes.items()):
            if i in live and callable(fn):
                live.update(args)

        steps = [(i, *key) for key, i in nodes.items() if i in live]

        # Determine when temporary nodes can be released
        last = {a: i for i, fn, *args in steps if callable(fn) for a in args}
        free = defaultdict(list)
        for a in last.keys() - self._outs:
            free[last[a]].append(a)

        # Attach to each step the nodes to release after it
        self._steps = [(i, fn, args, free[i]) for i, fn, *args in steps]

        leaves = [args[0] for i, fn, *args in steps if fn == 'var']
        self.vars = sorted(n for n in leaves if n not in self.syms)

    def __call__(self, vars):
        vals = {}

        for i, fn, args, free in self._steps:
            match fn, args:
                case 'var', [n]:
                    vals[i] = vars[n] if n in vars else self.syms[n]
                case 'const', [e]:
                    vals[i] = e.value
                case _:
                    vals[i] = fn(*[vals[a] for a in args])

            # Release operands which have no further uses
            for a in free:
                del vals[a]

        return [vals[i] for i in self._outs]

    def _parse(self, expr, env, nodes):
        for n, t in self._toks.items():
            if n in expr:
                expr = re.sub(rf'\b{re.escape(n)}\b', t, expr)

        return self._bind(parse_expr(expr, plain=True), env, nodes)

    def _bind(self, e, env, nodes):
        # Share structurally identical subexpressions
        node = lambda *key: nodes.setdefault(key, len(nodes))

        match e:
            case Number():
                return node('const', e)
            case Var(name=n) if n in env:
                return env[n]
            case Var(name=n):
                return node('var', self._names.get(n, n))
            case Unary(op=o, operand=a) if o in self.unops:
                fn, operands = self.unops[o], [a]
            case Binary(op=o, left=l, right=r) if o in self.binops:
                fn, operands = self.binops[o], [l, r]
            case Ternary(cond=c, true=t, false=f):
                fn, operands = np.where, [c, t, f]
            case Call(func=Var(name=f), args=operands) if f in self.syms:
                fn = self.syms[f]
                if not callable(fn) or len(operands) != fn.nin:
                    raise ValueError(f'Invalid call to {f}')
            case _:
                raise ValueError('Invalid expression')

        # Bind the operands ahead of the operation itself
        args = [self._bind(a, env, nodes) for a in operands]
        return node(fn, *args)


def subst_expr_vars(expr, subs):
    # Substitute whole-word variable names with parenthesised expressions
    if not subs:
        return expr

    p = '|'.join(re.escape(k) for k in subs)
    return re.sub(rf'\b({p})\b', lambda m: f'({subs[m[1]]})', expr)


def resolve_aux(aux):
    # Expand references to earlier definitions so each is self-contained
    res = {}
    for k, v in aux.items():
        res[k] = subst_expr_vars(v, res)

    return res
