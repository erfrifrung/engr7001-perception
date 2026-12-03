#!/usr/bin/env python3
"""Probe: does cancelling the twin's calibration wizard leave a WP3 grandchild (register_board.py) running?

Reproduces the process tree of the digital twin's GUI Recalibrate path without ROS or cameras:

  calib_launcher.py  --Popen(start_new_session=True)-->  calib_wizard.py
      calib_wizard.run_wp3(): subprocess.run(['bash', '-c', 'cd WP3 && source scripts/lab_env.sh && python3 ...'])
  cancel = SIGTERM to the wizard only (calib_launcher.cancel), wizard turns SIGTERM into KeyboardInterrupt.

Whether the grandchild survives depends on whether bash exec()s the last command of the `&&` list (then the Python
grandchild IS subprocess.run's child and gets killed) or forks it (then only bash is killed and Python is orphaned).
Run this on the lab PC to answer it for the lab's bash:

  python3 audit/probe_wizard_cancel.py
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

WIZARD = textwrap.dedent('''
    import signal, subprocess, sys
    def _term(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _term)            # calib_wizard.py main(): SIGTERM -> KeyboardInterrupt
    full = f'cd "{sys.argv[1]}" && source ./lab_env.sh && {sys.argv[2]}'
    try:
        subprocess.run(['bash', '-c', full], capture_output=True, text=True)   # calib_wizard.run_wp3
    except KeyboardInterrupt:
        sys.exit(1)
''')


def _alive(pid: int) -> bool:
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] not in ('Z', 'X')
    except OSError:
        return False


def probe(force_fork: bool = False, settle_s: float = 1.5) -> dict:
    """Run the wizard tree, cancel it like calib_launcher does, and report whether the grandchild survived.

    force_fork appends `; true` so bash cannot exec the Python command (models a WP3 command line that is not a
    plain last command, or a bash that does not optimise the fork away)."""
    with tempfile.TemporaryDirectory() as d:
        dp = Path(d)
        (dp / 'lab_env.sh').write_text('export WP3_PROBE=1\n')
        (dp / 'wizard.py').write_text(WIZARD)
        pidfile = dp / 'gc.pid'
        cmd = (f'python3 -c "import os,time; open(\'{pidfile}\',\'w\').write(str(os.getpid())); '
               f'time.sleep(30)"') + (' ; true' if force_fork else '')
        wiz = subprocess.Popen([sys.executable, str(dp / 'wizard.py'), str(dp), cmd], start_new_session=True)
        t_end = time.monotonic() + 10.0
        while not pidfile.exists() and time.monotonic() < t_end:
            time.sleep(0.05)
        time.sleep(0.2)
        gc = int(pidfile.read_text())
        gc_ppid = int(Path(f'/proc/{gc}/stat').read_text().split()[3])
        wiz.send_signal(signal.SIGTERM)              # calib_launcher.cancel()
        try:
            wiz.wait(timeout=8.0)                    # calib_launcher's grace period
        except subprocess.TimeoutExpired:
            wiz.kill()
            wiz.wait()
        time.sleep(settle_s)
        survived = _alive(gc)
        if survived:
            os.kill(gc, signal.SIGKILL)
        bash = subprocess.run(['bash', '-c', 'echo $BASH_VERSION'], capture_output=True, text=True).stdout.strip()
        return {'bash_version': bash, 'grandchild_parent_was_wizard': gc_ppid == wiz.pid,
                'bash_execd_last_command': gc_ppid == wiz.pid, 'wizard_exit_code': wiz.returncode,
                'grandchild_survived_cancel': survived}


if __name__ == '__main__':
    print(json.dumps({'as_in_calib_wizard': probe(), 'forced_fork': probe(force_fork=True)}, indent=2))
