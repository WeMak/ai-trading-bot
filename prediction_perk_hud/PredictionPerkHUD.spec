# -*- mode: python ; coding: utf-8 -*-
# Build: pyinstaller --noconfirm --clean PredictionPerkHUD.spec
from PyInstaller.utils.hooks import collect_submodules, collect_data_files, collect_dynamic_libs

hiddenimports = [
    # Socket.IO stack (threading driver, no eventlet/gevent)
    'engineio.async_drivers.threading',
    'flask_socketio',
    'socketio', 'engineio',
    'simple_websocket', 'wsproto', 'h11',
    # Flask / Werkzeug / Jinja runtime pieces
    'jinja2.ext', 'werkzeug.serving', 'werkzeug.debug',
    # mss Windows backend
    'mss.windows',
]
hiddenimports += collect_submodules('socketio')
hiddenimports += collect_submodules('wsproto')

datas = collect_data_files('cv2')
binaries = collect_dynamic_libs('cv2')

a = Analysis(
    ['prediction_perk_hud.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        'eventlet', 'gevent', 'gevent_uwsgi', 'tornado',
        'tkinter', 'matplotlib', 'PyQt5', 'PySide2', 'PyQt6', 'PySide6',
        'IPython', 'pytest', 'pandas', 'scipy',
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='PredictionPerkHUD',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,              # UPX corrupts OpenCV/numpy DLLs -> keep off
    runtime_tmpdir=None,
    console=True,           # shows server URL + logs; set False for silent tray-style run
    disable_windowed_traceback=False,
    icon=None,
)
