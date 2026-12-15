# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Test the CustomSurfacePopup class of the `gui.py` module."""

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from _pytest.monkeypatch import MonkeyPatch
from PySide6.QtCore import Qt  # Change to PyQt6.QtCore if using PyQt6
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QWidget
from pytestqt.qtbot import QtBot

# Replace with your actual module import
from adsorpy.gui import CustomSurfacePopup


class TempFilePicker(QWidget):
    """Lightweight QWidget stand-in that supports a mockable .text() method."""

    def __init__(self, parent: QWidget | None = None, file_type: str = "") -> None:
        """Initialise the widget."""
        super().__init__(parent)
        self.text = MagicMock(return_value="/path/to/mock.cif")


@pytest.fixture
def mock_file_picker() -> Iterator[type[TempFilePicker]]:
    """Mock FilePickerWidget to isolate CustomSurfacePopup tests."""
    with patch("adsorpy.gui.FilePickerWidget", TempFilePicker) as mock_cls:
        yield mock_cls


@pytest.fixture
def popup(qtbot: QtBot, mock_file_picker: type[TempFilePicker]) -> CustomSurfacePopup:
    """Create and register the popup dialogue with qtbot."""
    dialog = CustomSurfacePopup()
    qtbot.addWidget(dialog)
    return dialog


def test_initial_state(popup: CustomSurfacePopup) -> None:
    """Verify default window title, widget values, and supercell tuple."""
    assert popup.windowTitle() == "Custom Surface Parameters"
    assert popup.get_supercell_nums() == (1, 1, 1)
    expected_len = 3
    assert len(popup.supercell_spinboxes) == expected_len

    for sb in popup.supercell_spinboxes:
        expected_minimum = 1
        expected_maximum = 999
        expected_value = 1
        assert sb.minimum() == expected_minimum
        assert sb.maximum() == expected_maximum
        assert sb.value() == expected_value

    assert popup.atom_filter.text() == ""
    expected_thickness = 99.0
    assert popup.surface_thickness.value() == expected_thickness


def test_supercell_spinbox_updates_tuple(popup: CustomSurfacePopup) -> None:
    """Changing spinbox values should update both the getter and cached tuple."""
    sb_x, sb_y, sb_z = popup.supercell_spinboxes

    sb_x.setValue(2)
    sb_y.setValue(4)
    sb_z.setValue(6)

    assert popup.get_supercell_nums() == (2, 4, 6)


def test_user_text_and_thickness_input(popup: CustomSurfacePopup, qtbot: QtBot) -> None:
    """Simulate user typing into the filter field and changing thickness."""
    filtervals = ("Fe", "O")
    expected_text = ", ".join(filtervals)
    qtbot.keyClicks(popup.atom_filter, expected_text)
    assert popup.atom_filter.text() == expected_text

    surf_thickness = 15.5
    popup.surface_thickness.setValue(surf_thickness)
    assert popup.surface_thickness.value() == surf_thickness


def test_dialog_accept_button(popup: CustomSurfacePopup, qtbot: QtBot, monkeypatch: MonkeyPatch) -> None:
    """Clicking OK should close the dialogue with Accepted status."""
    button_box = popup.findChild(QDialogButtonBox)
    assert button_box is not None
    ok_button = button_box.button(QDialogButtonBox.StandardButton.Ok)

    with qtbot.waitSignal(popup.accepted, timeout=1000):
        qtbot.mouseClick(ok_button, Qt.MouseButton.LeftButton)

    assert popup.result() == QDialog.DialogCode.Accepted


def test_dialog_cancel_button(popup: CustomSurfacePopup, qtbot: QtBot) -> None:
    """Clicking Cancel should close the dialogue with Rejected status."""
    button_box = popup.findChild(QDialogButtonBox)
    assert button_box is not None
    cancel_button = button_box.button(QDialogButtonBox.StandardButton.Cancel)

    with qtbot.waitSignal(popup.rejected, timeout=1000):
        qtbot.mouseClick(cancel_button, Qt.MouseButton.LeftButton)

    assert popup.result() == QDialog.DialogCode.Rejected


def test_validate_and_accept_missing_file(popup: CustomSurfacePopup) -> None:
    """Test validate_and_accept when no file has been selected and the OK button is pressed."""
    with (
        patch.object(popup.file_input, "text", return_value=""),
        patch("adsorpy.gui.QMessageBox.warning") as mock_warning,
        patch.object(popup, "accept") as mock_accept,
    ):
        popup.validate_and_accept()

        mock_warning.assert_called_once_with(popup, "Missing File", "Please select a CIF file first.")
        mock_accept.assert_not_called()
