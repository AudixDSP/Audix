# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for Audix Windows x64 onedir build."""

import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

datas = [
    ("config-default.json", "."),
    ("deps-manifest.json", "."),
    ("ui/theme/template.qss", "ui/theme"),
    ("assets/icons/app_icon.ico", "assets/icons"),
    ("assets/icons/audix_logo.svg", "assets/icons"),
]
if os.path.isfile("build/VERSION"):
    datas.append(("build/VERSION", "."))

binaries = [
    ("bin/win_x64/rnnoise.dll", "bin/win_x64"),
    ("bin/win_x64/df.dll", "bin/win_x64"),
    ("bin/win_x64/webrtc_audio_processing.dll", "bin/win_x64"),
    ("bin/win_x64/audix_dsp.dll", "bin/win_x64"),
]

for pkg in ("_sounddevice_data", "accessible_output2", "qtawesome"):
    datas += collect_data_files(pkg)
    binaries += collect_dynamic_libs(pkg)

binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "sounddevice",
    "_sounddevice_data",
    "samplerate",
    "accessible_output2",
    "qtawesome",
    "onnxruntime",
    "pedalboard",
    "pedalboard_native",
    "proctap",
    "proctap.backends.windows",
    "pycaw",
    "pycaw.pycaw",
    "comtypes",
    "comtypes.stream",
    "win32com",
    "win32com.client",
    "win32api",
    "pythoncom",
    "pywintypes",
]
hiddenimports += collect_submodules("core.auxiliary")
hiddenimports += collect_submodules("dsp.filters")
hiddenimports += collect_submodules("ui.widgets.filter_cards")
hiddenimports += collect_submodules("accessible_output2")

excludes = [
    "pytest",
    "hypothesis",
    "ruff",
    "basedpyright",
    "import_linter",
    "importlinter",
    "vulture",
    "tkinter",
    "_tkinter",
    "numba",
    "llvmlite",
    "matplotlib",
    "tests",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Audix",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/icons/app_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Audix",
)
