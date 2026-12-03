"""Install permissive stand-ins for ROS 2 Python packages so ROS-free maths can be imported off-robot.

Perception-only message packages (WP3 never imports actuation or planning interfaces). Only for offline audits / CI
without ROS 2 Jazzy. Every attribute of a stubbed module is a MagicMock, so code that
merely *imports* rclpy, message types or tf2 at module level loads; anything that actually talks to ROS will not
work (and must not be exercised by tests using these stubs).

    import ros_stubs
    with ros_stubs.stubbed():                 # stubs exist only while the module is imported
        from scripts.register_board import fit_board_camera_single_frame
"""
from __future__ import annotations

import contextlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from unittest import mock

ROS_ROOTS = (
    'rclpy', 'std_msgs', 'geometry_msgs', 'sensor_msgs', 'builtin_interfaces', 'tf2_ros', 'tf2_msgs',
    'visualization_msgs', 'vision_msgs', 'cv_bridge', 'message_filters',
)


class _StubModule(types.ModuleType):
    def __getattr__(self, name):           # any symbol: a MagicMock (classes, functions, constants)
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        val = mock.MagicMock(name=f'{self.__name__}.{name}')
        setattr(self, name, val)
        return val


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ROS_ROOTS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        m.__ros_stub__ = True
        return m

    def exec_module(self, module):
        return None


@contextlib.contextmanager
def stubbed():
    """Stubs only for the duration of the block (other tests still see ROS 2 as missing and skip as before)."""
    if importlib.util.find_spec('rclpy') is not None:
        yield False
        return
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    try:
        yield True
    finally:
        sys.meta_path.remove(finder)
        for name in [n for n, m in sys.modules.items() if getattr(m, '__ros_stub__', False)]:
            del sys.modules[name]
