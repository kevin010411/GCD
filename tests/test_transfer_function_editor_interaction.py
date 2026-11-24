import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication

from src.gcd.domain import DataRange, TransferFunction
from src.gcd.presentation.qt.widgets.transfer_function_editor import (
    TransferFunctionCanvas,
    TransferFunctionEditor,
)


class _MouseEvent:
    def __init__(self, x: float, y: float, *, button=Qt.MouseButton.LeftButton):
        self._position = QPointF(x, y)
        self._button = button
        self.accepted = False

    def position(self):
        return self._position

    def button(self):
        return self._button

    def buttons(self):
        return self._button

    def accept(self):
        self.accepted = True


class TransferFunctionEditorInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_drag_emits_live_changes_and_finishes_on_release(self) -> None:
        canvas = TransferFunctionCanvas()
        canvas.resize(320, 220)
        live_changes = []
        finished = []
        canvas.transfer_function_changed.connect(lambda *args: live_changes.append(args))
        canvas.transfer_function_change_finished.connect(lambda *args: finished.append(args))
        start = canvas._point_position(canvas.transfer_function.control_points[0])

        canvas.mousePressEvent(_MouseEvent(start.x(), start.y()))
        canvas.mouseMoveEvent(_MouseEvent(160, 100))

        self.assertEqual(len(live_changes), 1)
        self.assertEqual(len(finished), 0)

        canvas.mouseReleaseEvent(_MouseEvent(160, 100))

        self.assertEqual(len(finished), 1)

    def test_legend_formats_ticks_using_the_displayed_range(self) -> None:
        editor = TransferFunctionEditor()
        transfer = TransferFunction.heatmap_preset()
        for data_range, value, expected in (
            (DataRange(0, 1), 0.125, "0.13"),
            (DataRange(0, 1), 1, "1.00"),
            (DataRange(1000, 1100), 1012.5, "1012.5"),
            (DataRange(-75, 75), 18.75, "19"),
            (DataRange(-1, 1), -0.125, "-0.125"),
        ):
            with self.subTest(data_range=data_range, value=value):
                editor.set_transfer_function(transfer, data_range)
                self.assertEqual(editor.axis._formatter(value), expected)


if __name__ == "__main__":
    unittest.main()
