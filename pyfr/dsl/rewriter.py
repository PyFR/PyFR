from pyfr.dsl.lexer import Lexer
from pyfr.dsl.nodes import (DSLVar, Float, Transformer, Var, VarDecl,
                            unwrap_index)
from pyfr.dsl.parser import Parser


def parse_expr(code, plain=False):
    p = Parser(Lexer(code, plain=plain))
    expr = p.expression(0)

    # Trailing tokens would otherwise be silently discarded
    if p.tok.kind != 'EOF':
        raise SyntaxError(f'Unexpected {p.tok.value!r} in expression: {code}')

    return expr


def parse_stmt(code):
    return Parser(Lexer(code)).statement()


def parse_program(code, types=()):
    return Parser(Lexer(code, types=types)).parse()


def rename_vars(ast, renames):
    def rename(node):
        match node:
            case Var(name) | DSLVar(name) if name in renames:
                return renames[name]
            case VarDecl(vt, n, sz, init, const=c, shared=sh) if n in renames:
                r = renames[n]

                # Only a plain variable can stand in for a declaration
                if isinstance(r, Var):
                    sz = [rename(s) for s in sz] if sz else None
                    init = rename(init) if init else None
                    return VarDecl(vt, r.name, sz, init, const=c, shared=sh)
                else:
                    return node.map(rename)
            case _:
                return node.map(rename)

    return rename(ast)


class Rewriter(Transformer):
    def __init__(self, rules):
        self.rules = rules

    def transform(self, node, args):
        self.args = args

        return self.visit(node)

    def visit(self, node):
        # Check the arity is consistent
        n, ix = unwrap_index(node)
        args = self.args
        if n in args and len(ix) > args[n].nidx:
            raise ValueError(f'Too many indices for {n}')

        # Pass the rules the complete chain of indices of an argument reference
        if n in args:
            ix = [self.visit(i) for i in ix]

            # Extract the name and indices, then look up a matching arg
            arg = args[n]
            for r in self.rules:
                if (result := r(n, ix, arg)) is not None:
                    return result

            # Any argument reference which survives had no applicable rule
            raise ValueError(f'No matching rule for {n}')
        else:
            return super().visit(node)


class FloatSuffixer(Transformer):
    def rewrite(self, node):
        if isinstance(node, Float) and not node.suffix:
            return Float(node.value, 'f', node.ishex)
        else:
            return node
