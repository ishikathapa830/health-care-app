"""
Simple one-file launcher for the Streamlit app.

Usage (from workspace root):
  python run_app_simple.py

This script will:
- Prefer the workspace .venv/python if present (it will re-exec into it)
- Set `JOBLIB_START_METHOD=spawn` and `LOKY_MAX_CPU_COUNT=1` to avoid
  known loky/joblib issues on Windows + newer Python versions
- Launch Streamlit for `Data_Analysis_Internship/app.py` on an available port
"""
from __future__ import annotations
import os
import sys
import socket
from pathlib import Path
import subprocess


def find_workspace_venv(start: Path | str) -> str | None:
    p = Path(start).resolve()
    for _ in range(8):
        candidate = p / '.venv'
        if candidate.is_dir():
            win_py = candidate / 'Scripts' / 'python.exe'
            unix_py = candidate / 'bin' / 'python'
            if win_py.exists():
                return str(win_py)
            if unix_py.exists():
                return str(unix_py)
        p = p.parent
    return None


def find_free_port(start: int = 8501) -> int:
    port = start
    while port < start + 100:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                port += 1
    return start


def main() -> None:
    root = Path(__file__).resolve().parent

    # If a workspace .venv exists and we're not already running inside it, re-launch using it
    venv_py = find_workspace_venv(root)
    if venv_py:
        venv_py_resolved = Path(venv_py).resolve()
        current_py = Path(sys.executable).resolve()
        if venv_py_resolved != current_py and os.environ.get('__RUN_APP_RELAUNCHED') != '1':
            print(f"Re-launching using workspace venv: {venv_py}")
            # Prepare environment for the relaunched interpreter so env vars are set before imports
            new_env = os.environ.copy()
            new_env['__RUN_APP_RELAUNCHED'] = '1'
            new_env['PYTHONIOENCODING'] = new_env.get('PYTHONIOENCODING', 'utf-8')
            new_env['JOBLIB_START_METHOD'] = new_env.get('JOBLIB_START_METHOD', 'spawn')
            new_env['LOKY_MAX_CPU_COUNT'] = new_env.get('LOKY_MAX_CPU_COUNT', '1')
            # Use subprocess on Windows instead of os.execve
            sys.exit(subprocess.call([str(venv_py_resolved), str(Path(__file__).resolve())], env=new_env))

    # Set env vars to avoid loky/joblib startup crash
    os.environ['PYTHONIOENCODING'] = os.environ.get('PYTHONIOENCODING', 'utf-8')
    os.environ['JOBLIB_START_METHOD'] = os.environ.get('JOBLIB_START_METHOD', 'spawn')
    os.environ['LOKY_MAX_CPU_COUNT'] = os.environ.get('LOKY_MAX_CPU_COUNT', '1')

    port = find_free_port()
    ip = '127.0.0.1'
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
    except Exception:
        pass

    print('\n' + '=' * 60)
    print('Starting Healthcare Predictive Analytics (Streamlit)')
    print('=' * 60)
    print(f"Local: http://localhost:{port}")
    print(f"Network: http://{ip}:{port}\n")

    cmd = [sys.executable, '-m', 'streamlit', 'run', 'Data_Analysis_Internship/app.py', '--server.address', '0.0.0.0', '--server.port', str(port)]
    print('Running: ' + ' '.join(cmd))
    subprocess.run(cmd, check=False)


if __name__ == '__main__':
    main()
