# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Bharat AI Windows desktop build.

Build with:
    .venv/Scripts/python.exe -m PyInstaller --noconfirm --clean BharatAI.spec

or run build_exe.ps1, which also copies the editable .streamlit folder next to
the executable and (optionally) creates a zip archive.
"""

import importlib.metadata
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

PROJECT_ROOT = Path(SPECPATH).resolve()
APP_NAME = "BharatAI"

datas = []
binaries = []
hiddenimports = []


def collect_tree(src_rel: str, dest: str) -> None:
    """Bundle a file or directory tree without __pycache__ artifacts."""
    src = PROJECT_ROOT / src_rel
    if not src.exists():
        raise SystemExit(f"Required bundle input missing: {src}")
    if src.is_file():
        datas.append((str(src), dest))
        return
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        if "__pycache__" in item.parts or item.suffix.lower() in {".pyc", ".pyo"}:
            continue
        rel = item.relative_to(src)
        target = (Path(dest) / rel.parent).as_posix()
        datas.append((str(item), target))


# Application code. These files are executed by the bundled Streamlit runtime
# from the bundle directory, so they are shipped as data (readable source).
collect_tree("app.py", ".")
collect_tree("pages", "pages")
collect_tree("src", "src")
collect_tree("utils", "utils")
collect_tree("config", "config")

# Runtime data and the trained model artifacts.
collect_tree("models/saved_model", "models/saved_model")
collect_tree("data/processed/training_data.csv", "data/processed")
collect_tree("data/sample/indore_sample.csv", "data/sample")
collect_tree("artifacts/model_card.md", "artifacts")

# Streamlit and Plotly rely on dynamic imports, static assets and package data.
for _package in ("streamlit", "plotly"):
    _datas, _binaries, _hidden = collect_all(_package)
    datas += _datas
    binaries += _binaries
    hiddenimports += _hidden

# Third-party modules imported by the app at runtime. The app's own files are
# bundled as data, so PyInstaller's analyzer cannot discover these imports by
# scanning app.py / pages / src / utils; list them explicitly.
hiddenimports += [
    "pandas",
    "numpy",
    "scipy",
    "sklearn",
    "sklearn.ensemble",
    "sklearn.ensemble._forest",
    "sklearn.inspection",
    "sklearn.metrics",
    "sklearn.tree",
    "sklearn.tree._tree",
    "joblib",
    "plotly.graph_objects",
    "plotly.express",
    "openai",
    "httpx",
    "requests",
    "dotenv",
    "altair",
    "pyarrow",
]

# Copy package metadata for every installed distribution so runtime calls to
# importlib.metadata.version(...) (e.g. Streamlit's own version lookup) work.
_seen: set[str] = set()
for _dist in importlib.metadata.distributions():
    _name = _dist.metadata.get("Name")
    if not _name or _name.lower() in _seen:
        continue
    _seen.add(_name.lower())
    try:
        datas += copy_metadata(_name)
    except Exception:
        pass

a = Analysis(
    ["launcher.py"],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "xgboost",
        "matplotlib",
        "seaborn",
        "pytest",
        "_pytest",
        "IPython",
        "jupyter",
        "notebook",
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide6",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJECT_ROOT / "assets" / "bharat_ai.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
