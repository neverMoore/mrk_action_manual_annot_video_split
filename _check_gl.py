import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import sys
import pyqtgraph.opengl as gl
from PyQt6.QtWidgets import QApplication
app = QApplication(sys.argv)
w = gl.GLViewWidget()
print("GLViewWidget OK")
grid = gl.GLGridItem()
w.addItem(grid)
print("GLGridItem OK")
scatter = gl.GLScatterPlotItem(pos=[[0,0,0],[1,1,1]], size=5)
w.addItem(scatter)
print("GLScatterPlotItem OK")
sp = gl.GLLinePlotItem(pos=[[0,0,0],[1,0,0]])
w.addItem(sp)
print("GLLinePlotItem OK")
print("pyqtgraph OpenGL 全部可用")
