import importlib

for m in ["pyqtgraph", "PyQt5", "PyQt6", "PySide2", "PySide6", "cv2", "numpy"]:
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, "__version__", "")
        print(f"{m:12s} OK      {ver}")
    except Exception as e:
        print(f"{m:12s} MISSING ({type(e).__name__})")
