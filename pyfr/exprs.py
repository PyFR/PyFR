from collections import defaultdict
import operator as op
import re

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from pyfr.dsl import Simplifier, parse_expr
from pyfr.dsl.derivs import Differentiator
from pyfr.dsl.nodes import Binary, Call, Number, Ternary, Unary, Var
from pyfr.dsl.types import FLOAT_TYPES, Environment
from pyfr.util import digest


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
        # Parse the expression unless it has been already
        if isinstance(expr, str):
            for n, t in self._toks.items():
                if n in expr:
                    expr = re.sub(rf'\b{re.escape(n)}\b', t, expr)

            expr = parse_expr(expr, plain=True)

        return self._bind(expr, env, nodes)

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


class Sym(NDArrayOperatorsMixin):
    # Forms kernels give the operators NumPy applies as functions
    fmts = {
        np.add: '({} + {})', np.subtract: '({} - {})',
        np.multiply: '({}*{})', np.divide: '({}/{})', np.negative: '(-{})',
        np.less: '({} < {})', np.less_equal: '({} <= {})',
        np.greater: '({} > {})', np.greater_equal: '({} >= {})',
        np.bitwise_and: '({} && {})', np.bitwise_or: '({} || {})'
    }

    def __init__(self, expr, lets={}):
        self.expr, self.lets = expr, lets

    def __str__(self):
        return self.expr

    @classmethod
    def apply(cls, fmt, *args):
        # Leave operations on differentiated values to them
        if any(isinstance(a, Dual) for a in args):
            return NotImplemented

        # Take plain numbers as literals
        args = [a if isinstance(a, cls) else cls(repr(float(a))) for a in args]

        # Carry forward the named values the operands depend on
        lets = {}
        for a in args:
            for name, val in a.lets.items():
                if lets.setdefault(name, val).expr != val.expr:
                    raise ValueError(f'Conflicting definitions of {name}')

        return cls(fmt.format(*args), lets)

    def __bool__(self):
        raise TypeError('Symbols have no truth value')

    def __radd__(self, lhs):
        # Let the builtin sum start from zero
        return self if lhs == 0 else self.apply('({} + {})', lhs, self)

    def __array_ufunc__(self, ufunc, method, *args):
        esyms = ExprEvaluator.syms
        fns = {fn: n for n, fn in esyms.items() if callable(fn)}

        # Apply an operator in the form kernels give it
        if ufunc in self.fmts:
            return self.apply(self.fmts[ufunc], *args)
        # Name a function as expressions do
        elif ufunc in fns:
            fmt = ', '.join(['{}']*len(args))

            return self.apply(f'{fns[ufunc]}({fmt})', *args)
        else:
            return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        # Select between two values according to a condition
        if func is np.where:
            return self.apply('({} ? {} : {})', *args)
        else:
            return NotImplemented


class Dual(NDArrayOperatorsMixin):
    # Take the operands to be of the type kernels compute in
    env = Environment(FLOAT_TYPES['fpdtype_t'])

    def __init__(self, val, dot):
        self.val, self.dot = val, dot

    @classmethod
    def dots(cls, vals):
        # Extract the derivatives from a collection of values
        if isinstance(vals, dict):
            return {k: cls.dots(v) for k, v in vals.items()}
        elif isinstance(vals, list):
            return [cls.dots(v) for v in vals]
        elif isinstance(vals, cls):
            return vals.dot
        else:
            return 0.0

    @classmethod
    def vals(cls, duals):
        # Extract the values from a collection of differentiated values
        if isinstance(duals, list):
            return [cls.vals(v) for v in duals]
        elif isinstance(duals, cls):
            return duals.val
        else:
            return duals

    def __array_ufunc__(self, ufunc, method, *args):
        # Write the operation as kernels do in terms of named operands
        xs = [f'x{i}' for i in range(len(args))]
        expr = parse_expr(str(ufunc(*map(Sym, xs))), plain=True)

        # Differentiate it by the rules kernels use
        active = {x for x, a in zip(xs, args) if isinstance(a, Dual)}
        diff = Differentiator(active, set(), set(), 'd{}'.format)
        rule = Simplifier(self.env).simplify_fully(diff.diff(expr))

        # Evaluate the operation and its derivative together
        vals = dict(zip(xs, Dual.vals(list(args))))
        dots = {f'd{x}': Dual.dots(a) for x, a in zip(xs, args)}
        val, dot = ExprEvaluator([expr, rule])(vals | dots)

        # Hand back a result which does not vary as a plain value
        return val if isinstance(rule, Number) else Dual(val, dot)

    def __array_function__(self, func, types, args, kwargs):
        # Differentiate a function as an operator
        return self.__array_ufunc__(func, '__call__', *args)


def tangent(fn, x, dx):
    # Evaluate the derivatives of a function along a direction
    return Dual.dots(fn([Dual(v, dv) for v, dv in zip(x, dx)]))


class Tangent:
    def __init__(self, fn, n):
        self._names = [f'{p}{i}' for p in ('x', 'dx') for i in range(n)]
        vars = [Sym(v) for v in self._names]

        # Differentiate the function in terms of symbols
        outs = np.array(tangent(fn, vars[:n], vars[n:]))
        self._shape = outs.shape
        outs = [Sym.apply('{}', v) for v in outs.flat]

        # Evaluate the derivatives and the values they share together
        defs = {k: v.expr for o in outs for k, v in o.lets.items()}
        self._eval = ExprEvaluator([o.expr for o in outs], defs)

    def __call__(self, x, dx):
        vals = self._eval(dict(zip(self._names, [*x, *dx])))

        return vals if self._shape else vals[0]


def syms(name, *shape):
    # Name each component of an array after its indices
    if shape:
        n, *shape = shape
        return [syms(f'{name}[{i}]', *shape) for i in range(n)]
    else:
        return Sym(name)


def let(name, val):
    match val:
        # Name a differentiated value and its derivative alike
        case Dual():
            return Dual(let(name, val.val), let(f'd{name}', val.dot))
        # Have kernels hold a symbolic value in a temporary of the given name
        case Sym():
            # Tell the values given one name apart by their expressions
            name = f'{name}_{digest(val.expr)[:8]}'

            return Sym(name, val.lets | {name: val})
        case _:
            return val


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
