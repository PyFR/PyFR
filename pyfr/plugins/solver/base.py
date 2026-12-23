from pyfr.plugins.base import BasePlugin
from pyfr.plugins.mixins import InSituMixin


class BaseSolverPlugin(InSituMixin, BasePlugin):
    prefix = 'solver'
