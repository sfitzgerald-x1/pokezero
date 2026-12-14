"""Edit what a simulator reader decodes, inside that reader's module only (stdlib only).

A reader runs the pinned simulator through its module-level `subprocess` and decodes the JSON it prints.
`decoded_edit(module, edit)` replaces that module's `subprocess` name for the duration of a `with` block by a shim
whose `run` and `check_output` call the real functions and pass the decoded output through `edit` (a function from the
decoded value to the value the reader should see). Every other attribute is the real module's. Nothing else in the
process sees the shim, so other modules' simulator calls are unchanged.
"""
import contextlib
import copy
import json
import subprocess
from unittest import mock


class _Shim:
    def __init__(self, edit):
        self._edit = edit

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def _edited(self, text):
        return json.dumps(self._edit(copy.deepcopy(json.loads(text))))

    def run(self, *args, **kwargs):
        result = subprocess.run(*args, **kwargs)
        out = self._edited(result.stdout)
        result.stdout = out if isinstance(result.stdout, str) else out.encode()
        return result

    def check_output(self, *args, **kwargs):
        result = subprocess.check_output(*args, **kwargs)
        out = self._edited(result)
        return out if isinstance(result, str) else out.encode()


@contextlib.contextmanager
def decoded_edit(module, edit):
    with mock.patch.object(module, 'subprocess', _Shim(edit)):
        yield


def setting(path, value):
    """An edit that sets the decoded value at `path` (keys and indices) to `value`; `value=DELETE` removes it."""
    def edit(decoded):
        node = decoded
        for key in path[:-1]:
            node = node[key]
        if value is DELETE:
            del node[path[-1]]
        else:
            node[path[-1]] = value
        return decoded
    return edit


DELETE = object()


def when(key, edit):
    """Apply `edit` only to a decoded dict that has `key`; a reader's other simulator calls pass through unchanged."""
    return lambda decoded: edit(decoded) if type(decoded) is dict and key in decoded else decoded
