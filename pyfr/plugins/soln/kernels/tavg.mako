<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

typedef ${'fpdtype_t' if use_kahan else 'double'} acctype_t;

<%pyfr:kernel name='tavg' ndim='2'
              u='in ${"view " if use_views else ""}fpdtype_t[${str(nvars)}]'
              gradu='in ${"view " if use_views else ""}fpdtype_t[${str(ndims)}][${str(nvars)}]'
              acc='inout acctype_t[${str(nexprs)}]'
              acc_comp='inout fpdtype_t[${str(nexprs)}]'
              prev='inout fpdtype_t[${str(nexprs)}]'
              wdt='scalar fpdtype_t'>
    fpdtype_t pri[${nvars}];
% if svars:
    fpdtype_t state[${len(svars)}];
% endif
    ${pyfr.expand('state', 'u', pri='pri', **svars)};
% if has_grads:
    fpdtype_t grad_pri[${nvars}][${ndims}];
% if gvars:
    fpdtype_t grad_state[${len(gvars)}][${ndims}];
% endif
    ${pyfr.expand('grad_state', 'u', 'gradu', pri='grad_pri', **gvars)};
% endif
% for i, expr in enumerate(exprs):
    {
        fpdtype_t curr = ${expr};
        fpdtype_t ppc = prev[${i}] + curr;
% if use_kahan:
        acctype_t nacc;
        #pragma pyfr fp-precise
        {
            fpdtype_t y = wdt*ppc - acc_comp[${i}];
            nacc = acc[${i}] + y;
            acc_comp[${i}] = (nacc - acc[${i}]) - y;
        }
% else:
        acctype_t nacc = acc[${i}] + wdt*ppc;
% endif
        acc[${i}] = nacc;
        prev[${i}] = curr;
    }
% endfor
</%pyfr:kernel>
