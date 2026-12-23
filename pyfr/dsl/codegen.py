from math import copysign

from pyfr.dsl.nodes import (ArrayInit, Assign, Binary, Block, Break, Call,
                            Cast, Comment, Continue, DoWhile, DSLCall, DSLVar,
                            ExprStmt, Float, For, If, Index, Int, MultiDecl,
                            Number, Postfix, Program, Region, String, Ternary,
                            Typedef, Unary, Var, VarDecl, While,
                            COMPOUND_ASSIGN, PRECEDENCE, RIGHT_ASSOC)


class BaseCodeGenerator:
    _exprs = (Assign, Binary, Call, Cast, DSLCall, DSLVar, Float, Index, Int,
              Postfix, String, Ternary, Unary, Var)

    # Anything which is not an operator never needs parenthesising
    _non_op_prec = max(PRECEDENCE.values(), default=0) + 1

    # Spellings of the functions a backend knows by another name
    func_names = {}

    # Binary operators which have a compound assignment form
    _compound = frozenset(op[:-1] for op in COMPOUND_ASSIGN)

    # Escape sequences for string literals
    _str_esc = str.maketrans({'\\': '\\\\', '"': '\\"', '\n': '\\n',
                              '\t': '\\t', '\r': '\\r'})

    # Region kinds to the text which opens them
    region_markers = {}

    # Spellings of the intrinsic calls a backend provides to the body
    intrinsics = {}

    # Text which indents a statement by one level of nesting
    ind = ' '*4

    @classmethod
    def generate(cls, ast):
        if isinstance(ast, Program):
            return cls._generate_program(ast)
        elif isinstance(ast, cls._exprs):
            return cls._generate_expr(ast)
        else:
            return cls._generate_statement(ast)

    # Lower a region kind to the text which opens it
    @classmethod
    def gen_region_open(cls, kind, args=()):
        marker = cls.region_markers.get(kind)

        # Substitute the region arguments, if any, into the marker
        if marker is not None:
            marker = marker.format(*(args or [''])).rstrip()

        return marker

    @classmethod
    def _generate_region(cls, node, nind):
        marker = cls.gen_region_open(node.kind, node.args)

        # Without a lowering, re-emit the pragma so the output re-parses
        if marker is None:
            if node.args:
                args = '(' + ', '.join(node.args) + ')'
            else:
                args = ''

            indent = nind*cls.ind
            block = cls._generate_block(node, nind)
            return f'#pragma pyfr {node.kind}{args}\n{indent}{block}'
        else:
            return cls._generate_block(node, nind, marker)

    @classmethod
    def _generate_program(cls, ast):
        stmts = (cls._gen_comments(s, '') + cls._generate_statement(s)
                 for s in ast.body)
        return '\n'.join(stmts)

    # Render the leading comment trivia of a node as prefix lines
    @classmethod
    def _gen_comments(cls, node, indent):
        cs = (cls._generate_statement(Comment(*c)) for c in node.comments)
        return ''.join(f'{c}\n{indent}' for c in cs)

    @classmethod
    def _generate_statement(cls, stmt, nind=0):
        match stmt:
            case Typedef(old, new):
                return f'typedef {old} {new};'
            case Comment(kind, text):
                return f'// {text}' if kind == 'line' else f'/* {text} */'
            case VarDecl():
                return cls._generate_var_decl(stmt)
            case MultiDecl():
                return cls._generate_multi_decl(stmt)
            case Block():
                return cls._generate_block(stmt, nind)
            case Region():
                return cls._generate_region(stmt, nind)
            case If():
                return cls._generate_if(stmt, nind)
            case While():
                return cls._generate_while(stmt, nind)
            case For():
                return cls._generate_for(stmt, nind)
            case DoWhile():
                return cls._generate_do_while(stmt, nind)
            case Break():
                return 'break;'
            case Continue():
                return 'continue;'
            case ExprStmt():
                if stmt.expr is None:
                    return ';'
                else:
                    return cls._generate_expr(stmt.expr) + ';'
            case _:
                raise ValueError('Unknown statement type: '
                                 f'{type(stmt).__name__}')

    @classmethod
    def _generate_init(cls, node):
        if isinstance(node, ArrayInit):
            return cls._generate_array_init(node)
        else:
            return cls._generate_subexpr(node)

    @classmethod
    def _generate_sizes(cls, sizes):
        return ''.join(f'[{cls._generate_expr(s)}]' for s in sizes)

    @classmethod
    def _decl_prefix(cls, node):
        # Lead with the qualifiers and the type, which a shared load may omit
        quals = 'shared '*node.shared + 'const '*node.const

        return quals + (f'{node.vtype} ' if node.vtype else '')

    @classmethod
    def _generate_var_decl(cls, node, semi=True):
        result = cls._decl_prefix(node) + node.name

        if node.sizes:
            result += cls._generate_sizes(node.sizes)

        if node.init:
            result += ' = ' + cls._generate_init(node.init)

        return result + ';' if semi else result

    @classmethod
    def _generate_multi_decl(cls, node, semi=True):
        prefix = cls._decl_prefix(node.decls[0])

        parts = []
        for d in node.decls:
            part = d.name
            if d.sizes:
                part += cls._generate_sizes(d.sizes)
            if d.init:
                part += ' = ' + cls._generate_init(d.init)

            parts.append(part)

        result = prefix + ', '.join(parts)
        return result + ';' if semi else result

    @classmethod
    def _generate_array_init(cls, node):
        parts = [cls._generate_init(v) for v in node.values]

        return '{' + ', '.join(parts) + '}'

    @classmethod
    def _generate_block(cls, node, nind, marker=None):
        indent = (nind + 1)*cls.ind
        body = [indent + cls._gen_comments(s, indent) +
                cls._generate_statement(s, nind + 1) for s in node.body]

        if marker:
            body = [indent + ln for ln in marker.split('\n')] + body

        lines = ['{'] + body
        lines.append(nind*cls.ind + '}')

        return '\n'.join(lines)

    @classmethod
    def _format_stmt_body(cls, stmt, nind, comments=True):
        # Brace an if so that no later else can pair with it
        if isinstance(stmt, If):
            stmt = Block([stmt])

        sstr = cls._generate_statement(stmt, nind)

        # Indent an unbraced body one level past its keyword
        if isinstance(stmt, (Block, Region)):
            ind = nind*cls.ind
        else:
            ind = (nind + 1)*cls.ind

        pre = cls._gen_comments(stmt, ind) if comments else ''
        return f'\n{ind}{pre}{sstr}'

    @classmethod
    def _generate_if(cls, node, nind):
        indent = nind*cls.ind
        result = (f'if ({cls._generate_expr(node.cond)})'
                  f'{cls._format_stmt_body(node.then, nind)}')

        # Emit any comments on the else branch ahead of the keyword
        if isinstance(node.else_, If):
            pre = cls._gen_comments(node.else_, indent)
            estr = cls._generate_if(node.else_, nind)
            result += f'\n{indent}{pre}else {estr}'
        elif node.else_:
            pre = cls._gen_comments(node.else_, indent)
            ebody = cls._format_stmt_body(node.else_, nind, comments=False)
            result += f'\n{indent}{pre}else{ebody}'

        return result

    @classmethod
    def _generate_while(cls, node, nind):
        return (f'while ({cls._generate_expr(node.cond)})'
                + cls._format_stmt_body(node.body, nind))

    @classmethod
    def _generate_for(cls, node, nind):
        if node.init is None:
            istr = ''
        elif isinstance(node.init, VarDecl):
            istr = cls._generate_var_decl(node.init, semi=False)
        elif isinstance(node.init, MultiDecl):
            istr = cls._generate_multi_decl(node.init, semi=False)
        else:
            istr = cls._generate_expr(node.init)

        cstr = cls._generate_expr(node.cond) if node.cond else ''
        sstr = cls._generate_expr(node.step) if node.step else ''

        return (f'for ({istr}; {cstr}; {sstr})'
                + cls._format_stmt_body(node.body, nind))

    @classmethod
    def _generate_do_while(cls, node, nind):
        bstr = cls._generate_statement(node.body, nind)
        cond = cls._generate_expr(node.cond)

        if isinstance(node.body, Block):
            return f'do{bstr} while ({cond});'
        else:
            return f'do\n{(nind + 1)*cls.ind}{bstr} while ({cond});'

    @classmethod
    def _get_precedence(cls, expr):
        match expr:
            case Binary(op, _, _):
                return PRECEDENCE[op]
            case Ternary(_, _, _):
                return PRECEDENCE['?']
            case Assign(_, _):
                return PRECEDENCE['=']
            case Unary() | Cast():
                return PRECEDENCE['unary']
            case Number(val) if copysign(1, val) < 0:
                return PRECEDENCE['unary']
            case _:
                return cls._non_op_prec

    @classmethod
    def _generate_assign(cls, node):
        lstr = cls._generate_expr(node.left)

        # Recover a compound assignment where the target is reused
        match node.right:
            case Binary(op, l, r) if op in cls._compound and l == node.left:
                return f'{lstr} {op}= {cls._generate_subexpr(r)}'
            case _:
                return f'{lstr} = {cls._generate_subexpr(node.right)}'

    @classmethod
    def _generate_subexpr(cls, expr):
        # Parenthesise comma expressions in single-expression contexts
        estr = cls._generate_expr(expr)
        if cls._get_precedence(expr) < PRECEDENCE['=']:
            estr = f'({estr})'

        return estr

    @classmethod
    def _generate_operand(cls, expr):
        if cls._get_precedence(expr) < cls._non_op_prec:
            return f'({cls._generate_expr(expr)})'
        else:
            return cls._generate_expr(expr)

    @classmethod
    def _generate_expr(cls, expr):
        match expr:
            case Int(val, suffix, ishex):
                return (hex(val) if ishex else str(val)) + suffix
            case Float(val, suffix, ishex):
                val = float(val)

                return (val.hex() if ishex else str(val)) + suffix
            case String(val):
                return f'"{val.translate(cls._str_esc)}"'
            case Var(name):
                return name
            case Binary(op, left, right):
                prec = PRECEDENCE[op]
                if op == ',':
                    return (f'{cls._generate_expr(left)},'
                            f'{cls._generate_expr(right)}')
                # ** has no C spelling, so lower it to a call
                elif op == '**':
                    return (f'pow({cls._generate_subexpr(left)}, '
                            f'{cls._generate_subexpr(right)})')
                else:
                    lstr = cls._generate_expr(left)
                    rstr = cls._generate_expr(right)

                    # Equal precedence needs parens unless right associative
                    rprec = cls._get_precedence(right)
                    if rprec < prec + (op not in RIGHT_ASSOC):
                        rstr = f'({rstr})'

                    if cls._get_precedence(left) < prec:
                        lstr = f'({lstr})'

                    return f'{lstr} {op} {rstr}'
            case Unary(op, operand):
                return f'{op}{cls._generate_operand(operand)}'
            case Postfix(op, operand):
                return f'{cls._generate_operand(operand)}{op}'
            case Ternary(cond, true, false):
                tprec = PRECEDENCE['?']

                # A condition of equal precedence would reassociate
                cstr = cls._generate_expr(cond)
                if cls._get_precedence(cond) <= tprec:
                    cstr = f'({cstr})'

                tstr = cls._generate_expr(true)
                if cls._get_precedence(true) < tprec:
                    tstr = f'({tstr})'

                fstr = cls._generate_expr(false)
                if cls._get_precedence(false) < tprec:
                    fstr = f'({fstr})'

                return f'{cstr} ? {tstr} : {fstr}'
            case Assign():
                return cls._generate_assign(expr)
            case Call(Var(name), args):
                astr = ', '.join(cls._generate_subexpr(a) for a in args)

                return f'{cls.func_names.get(name, name)}({astr})'
            case Call(func, args):
                astr = ', '.join(cls._generate_subexpr(a) for a in args)

                return f'{cls._generate_operand(func)}({astr})'
            case Index(array, index):
                arr = cls._generate_operand(array)
                idx = cls._generate_expr(index)

                return f'{arr}[{idx}]'
            case Cast(ctype, inner):
                istr = cls._generate_expr(inner)
                if isinstance(inner, (Binary, Ternary, Assign)):
                    istr = f'({istr})'

                return f'({ctype}){istr}'
            case DSLCall(name, args) if name in cls.intrinsics:
                args = [cls._generate_expr(a) for a in args]
                return cls.intrinsics[name].format(*args)
            case DSLCall(name, args):
                astr = ', '.join(cls._generate_subexpr(a) for a in args)

                return f'@{name}({astr})'
            case DSLVar(name):
                return f'@{name}'
            case _:
                raise ValueError('Unknown expression type: '
                                 f'{type(expr).__name__}')
