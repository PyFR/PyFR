import re

from pyfr.plugins.common import get_elementscls


class BasePlugin:
    name = None
    when = {}
    suffix = None
    enabled = True
    nsteps = None
    trigger_cond = None
    trigger_action = 'activate'
    trigger_activated = False
    trigger_actions = frozenset()
    trigger_binds = {}
    trigger_fire_name = None

    def __init__(self, *, cfg, cfgsect, ndims):
        self.cfg = cfg
        self.cfgsect = cfgsect
        self.ndims = ndims

        tags = get_elementscls(cfg).tags(ndims, cfg)
        if not all(re.fullmatch(p, tags[t]) for t, p in self.when.items()):
            raise RuntimeError(f'System properties {tags} not supported '
                               f'by plugin {self.name}')

    def __call__(self, intg):
        pass

    def start(self, intg):
        pass

    def trigger_for(self, intg, action):
        raise NotImplementedError

    def finalise(self, intg):
        pass


class BaseCLIPlugin:
    name = None

    @classmethod
    def add_cli(cls, parser):
        pass
