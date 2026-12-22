"""Ask Windows not to slow this process down.

On battery, Windows runs background programs in "efficiency mode" on a core or two. That made
the detector 4x slower here (607 ms -> 149 ms per frame). A process may opt out for itself; no
system setting is changed.
"""

from __future__ import annotations

import ctypes
import sys

_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED = 1


class _ThrottlingState(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_ulong),
        ("control_mask", ctypes.c_ulong),
        ("state_mask", ctypes.c_ulong),
    ]


def use_full_speed() -> bool:
    """True if this process is now exempt from power throttling. Does nothing off Windows."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    state = _ThrottlingState(1, _EXECUTION_SPEED, 0)  # control it, and turn it off
    done = kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(), _POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)
    )
    return bool(done)
