import re

from pyfr.plugins.base import BasePlugin


class BasePostProcPlugin(BasePlugin):
    prefix = 'postproc'
    export_types = None
    grad_fields = frozenset()
    lap_fields = frozenset()
    needs_gridh = False
    fields = {}

    @property
    def needs_grads(self):
        return bool(self.grad_fields or self.lap_fields)
    # If the plugin modifies the data in place instead of adding fields
    transform = False

    # Prefix of the data source the plugin applies to
    source_prefix = None

    def __init__(self, source, cfg, export_type=None, kind=None, want=None):
        cfgsect = f'postproc-plugin-{self.name}'
        super().__init__(cfg=cfg, cfgsect=cfgsect, ndims=source.ndims)

        self.source = source
        self.kind = kind

        if export_type is not None:
            if not re.fullmatch(self.export_types, export_type):
                raise RuntimeError(f'Postproc {self.name} does not support '
                                   f'{export_type} export')

    def derived_fields(self, fields):
        return {}

    def prepare(self, mesh, soln):
        pass

    def run(self, data):
        no_grads = bool(self.grad_fields) and not data.has_grads
        no_laps = bool(self.lap_fields) and not data.has_laps
        if no_grads or no_laps:
            raise RuntimeError(f'Postproc {self.name} requires gradient '
                               'data in the solution')
        self._process(data)

    def _process(self, data):
        pass
