"""
日志查看：把 _summary_log.txt / JSON 日志解析为结构化数据，
并在一个可滚动的只读对话框中以 JSON 视图展示。
"""

from __future__ import annotations

import json
import os
from typing import Optional

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)


def build_log_payload(path: str) -> dict:
    """
    读取日志文件并返回可展示的 dict。

    - .json  : 直接解析
    - 其它    : 用 parse_annotation 解析标注文本后转成 dict
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "source": os.path.basename(path),
            "type": "json",
            "data": data,
        }

    # 文本标注日志：复用项目已有解析器
    try:
        from tools.parse_annot import parse_annotation
    except ImportError:  # 兜底：按项目根路径导入
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from tools.parse_annot import parse_annotation

    parsed = parse_annotation(path)
    return {
        "source": os.path.basename(path),
        "type": "annotation",
        "data": parsed,
    }


def to_json_text(payload: dict) -> str:
    """把 payload 序列化成便于阅读的 JSON 文本。"""
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def show_log_dialog(parent: Optional[QWidget], payload: dict) -> QDialog:
    """弹出日志对话框：只读 JSON 文本，支持滚轮滚动。"""
    dlg = QDialog(parent)
    dlg.setWindowTitle(f"日志 · {payload.get('source', '')}")
    dlg.resize(760, 600)

    lay = QVBoxLayout(dlg)
    editor = QPlainTextEdit()
    editor.setReadOnly(True)
    editor.setPlainText(to_json_text(payload))
    # 等宽字体，便于对齐
    font = QFont("Consolas")
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(10)
    editor.setFont(font)
    editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
    lay.addWidget(editor)

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dlg.reject)
    buttons.accepted.connect(dlg.accept)
    lay.addWidget(buttons)

    dlg.exec()
    return dlg
