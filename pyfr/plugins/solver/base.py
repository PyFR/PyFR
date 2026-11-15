from pyfr.plugins.base import BasePlugin
from pyfr.plugins.mixins import InSituMixin


class BaseSolverPlugin(InSituMixin, BasePlugin):
    prefix = 'solver'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Runtime extern binding
        self._extern_values = {}
        self._extern_binders = []

    def _update_extern_values(self):
        pass

    def _register_externs(self, intg, names, spec='scalar fpdtype_t'):
        self._update_extern_values()

        for eles in intg.system.ele_map.values():
            for name in names:
                eles.srcdefs.extern(name, spec)

        # Any kernel declaring one of the plugin's externs gets bound
        intg.system.register_kernel_callback(list(self._extern_values),
                                             self._extern_callback)

    def _extern_callback(self, kern):
        # Bind only those externs the kernel declares
        names = [n for n in self._extern_values if n in kern.argnames]
        binder = lambda **vals: kern.bind(**{n: vals[n] for n in names})

        self._extern_binders.append(binder)
        binder(**self._extern_values)

    def bind_externs(self):
        for b in self._extern_binders:
            b(**self._extern_values)
