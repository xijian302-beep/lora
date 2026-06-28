from __future__ import annotations

import tkinter as tk

import pytest

from lora_one_road.gui import LoraOneRoadApp


def test_gui_smoke_initializes_and_destroys() -> None:
    try:
        app = LoraOneRoadApp()
    except tk.TclError as exc:
        pytest.skip(f"Tk display is not available: {exc}")
    try:
        app.update_idletasks()
        assert app.title() == "LoraOneRoad"
        assert app.notebook.index("end") == 7
    finally:
        app.destroy()
