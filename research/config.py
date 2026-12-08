"""Dataset configuration loader.

``load(dataset)`` imports the matching ``config_<name>`` module and copies its
upper-case constants into this module's namespace, so the rest of the code can
read ``config.NUM_NODES`` etc.

All model / loss / optimizer settings live in the config files.
"""
import importlib

_DS_TO_CFG = {
    'SEED': 'seed',
    'FACED': 'faced',
    'THU_EP': 'thu_ep',
}

_current = None


def load(dataset):
    global _current
    key = _DS_TO_CFG[dataset]
    _current = importlib.import_module(f'research.config_{key}')
    for k in list(globals()):
        if k.isupper() and not k.startswith('_'):
            del globals()[k]
    for k in dir(_current):
        if k.isupper() and not k.startswith('_'):
            globals()[k] = getattr(_current, k)


load('SEED')
