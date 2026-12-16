<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.baseadvec.kernels.macros.smats'/>
<%include file='pyfr.solvers.baseadvecdiff.kernels.macros.artvisc'/>
<%include file='pyfr.solvers.baseadvecdiff.kernels.macros.transform_grad'/>
<%include file='pyfr.solvers.navstokes.kernels.macros.artvisc'/>
<%include file='pyfr.solvers.navstokes.kernels.macros.flux'/>

<% gradu = 'gradu' if 'fused' in ktype else 'f' %>
<% smats = 'smats_l' if 'linear' in ktype else 'smats' %>
<% rcpdjac = 'rcpdjac_l' if 'linear' in ktype else 'rcpdjac' %>
<% phys = 'physical' in ktype %>

<%pyfr:kernel name='tflux' ndim='2'
              u='in fpdtype_t[${str(nvars)}]'
              artvisc_vtx='in broadcast-col view(${str(nverts)}) fpdtype_t'
              f='inout fpdtype_t[${str(ndims)}][${str(nvars)}]'
              gradu='inout fpdtype_t[${str(ndims)}][${str(nvars)}]'
              smats='in fpdtype_t[${str(ndims)}][${str(ndims)}]'
              rcpdjac='in fpdtype_t'
              verts='in broadcast-col fpdtype_t[${str(nverts)}][${str(ndims)}]'
              upts='in broadcast-row fpdtype_t[${str(ndims)}]'
              avop='in broadcast-row fpdtype_t[${str(nverts)}]'>
% if 'linear' in ktype:
    shared vs = @load(verts);
    // Compute the S matrices
    fpdtype_t ${smats}[${ndims}][${ndims}], djac;
    ${pyfr.expand('calc_smats_detj', 'vs', 'upts', smats, 'djac')};
    fpdtype_t ${rcpdjac} = 1 / djac;
% endif

% if 'fused' in ktype and not phys:
    // Transform the corrected gradient
    ${pyfr.expand('transform_grad', gradu, smats, rcpdjac)};
% endif

    // Compute the flux (F = Fi + Fv)
    fpdtype_t ftemp[${ndims}][${nvars}];
    ${pyfr.expand('flux', 'u', gradu, 'ftemp')};
% if shock_capturing == 'artificial-viscosity':
    fpdtype_t artvisc;
    ${pyfr.expand('interp_artvisc', 'artvisc_vtx', 'avop', 'artvisc')};
    ${pyfr.expand('artificial_viscosity_add', 'u', gradu, 'ftemp', 'artvisc')};
% endif

% if phys:
    // Output the physical fluxes
% for i, j in pyfr.ndrange(ndims, nvars):
    f[${i}][${j}] = ftemp[${i}][${j}];
% endfor
% else:
    // Transform the fluxes
% for i, j in pyfr.ndrange(ndims, nvars):
    f[${i}][${j}] = ${' + '.join(f'{smats}[{i}][{k}]*ftemp[{k}][{j}]'
                                 for k in range(ndims))};
% endfor
% endif
</%pyfr:kernel>
