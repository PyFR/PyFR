<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:macro name='interp_artvisc' params='V, avop, av'>
% if shock_capturing == 'artificial-viscosity':
    av = ${' + '.join(f'avop[{i}]*V[{i}]' for i in range(nverts))};
% else:
    av = 0;
% endif
</%pyfr:macro>
