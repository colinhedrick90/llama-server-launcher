"""Dark blue / dark gray look for the launcher.

Fixed palette, not a user setting. Built on ttk's "clam" theme because it is
the one theme that honours colour options on every platform: the native
Windows themes ("vista", "xpnative") ignore field and border colours.

Native dialogs (Windows file pickers and message boxes) are drawn by the OS
and keep the system look; on Linux, Tk draws those too and picks up the
option-database colours set here.
"""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

# Window and panels: dark blue.
BG = "#17223a"
BG_DEEP = "#111a2e"  # unselected tabs, scrollbar troughs
BG_RAISED = "#1f2d4a"  # selected tab, tooltip
BORDER = "#34445f"

# Fillable fields: dark gray.
FIELD = "#2a2e35"
FIELD_DISABLED = "#22252b"

# Text.
FG = "#dde3ee"
FG_MUTED = "#8e9bb0"  # hints, ranges, status notes
FG_DISABLED = "#66708a"

# Buttons and highlights.
BUTTON = "#28395a"
BUTTON_ACTIVE = "#34507c"
BUTTON_PRESSED = "#1f2e4a"
ACCENT = "#3f73b5"  # selection, focus ring, checked boxes
SELECT_FG = "#ffffff"


def _colorref(hex_color: str) -> int:
    """'#rrggbb' -> Windows COLORREF (0x00BBGGRR)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return (b << 16) | (g << 8) | r


def _dark_title_bar(root: tk.Tk) -> None:
    """Windows only: dark title bar, tinted to match on Windows 11.

    Tk cannot style the native frame, so ask DWM directly. Every call is
    best-effort - older Windows versions reject attributes they do not know,
    and the window simply keeps its normal title bar. Linux title bars belong
    to the window manager and follow the desktop theme.
    """
    if sys.platform != "win32":
        return

    def apply() -> None:
        try:
            import ctypes

            root.update_idletasks()  # make sure the native frame exists
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
            if not hwnd:
                return
            set_attr = ctypes.windll.dwmapi.DwmSetWindowAttribute

            def attr(code: int, value: int) -> int:
                data = ctypes.c_int(value)
                return set_attr(hwnd, code, ctypes.byref(data), ctypes.sizeof(data))

            # DWMWA_USE_IMMERSIVE_DARK_MODE: 20 on current builds, 19 before 20H1.
            if attr(20, 1) != 0:
                attr(19, 1)
            attr(35, _colorref(BG))  # DWMWA_CAPTION_COLOR (Windows 11)
            attr(36, _colorref(FG))  # DWMWA_TEXT_COLOR (Windows 11)
            # Repaint the frame now rather than on the next focus change:
            # SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED
            ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        except Exception:
            pass  # cosmetic only

    # Run once the window is on screen; the frame handle does not exist before.
    def on_map(_event=None) -> None:
        root.unbind("<Map>", bind_id)
        root.after(0, apply)

    bind_id = root.bind("<Map>", on_map, add="+")


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    """Style every widget type the launcher uses. Call before building widgets,
    so plain Tk widgets pick up the option-database defaults."""
    root.configure(background=BG)
    _dark_title_bar(root)

    # Plain Tk widgets (Text, Listbox, Canvas, tooltip Label, the combobox
    # drop-down list, and Tk-drawn dialogs on Linux) read these defaults.
    for pattern, value in (
        ("*background", BG),
        ("*foreground", FG),
        ("*Text.background", FIELD),
        ("*Text.foreground", FG),
        ("*Text.insertBackground", FG),
        ("*Text.selectBackground", ACCENT),
        ("*Text.selectForeground", SELECT_FG),
        ("*Text.highlightThickness", 1),
        ("*Text.highlightBackground", BORDER),
        ("*Text.highlightColor", ACCENT),
        ("*Text.relief", "flat"),
        ("*Listbox.background", FIELD),
        ("*Listbox.foreground", FG),
        ("*Listbox.selectBackground", ACCENT),
        ("*Listbox.selectForeground", SELECT_FG),
        ("*Listbox.highlightThickness", 1),
        ("*Listbox.highlightBackground", BORDER),
        ("*Listbox.highlightColor", ACCENT),
        ("*Listbox.relief", "flat"),
        ("*Canvas.background", BG),
        ("*TCombobox*Listbox.background", FIELD),
        ("*TCombobox*Listbox.foreground", FG),
        ("*TCombobox*Listbox.selectBackground", ACCENT),
        ("*TCombobox*Listbox.selectForeground", SELECT_FG),
        ("*Entry.background", FIELD),
        ("*Entry.foreground", FG),
        ("*Entry.insertBackground", FG),
        ("*Button.background", BUTTON),
        ("*Button.foreground", FG),
        ("*Button.activeBackground", BUTTON_ACTIVE),
        ("*Button.activeForeground", FG),
    ):
        root.option_add(pattern, value)

    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(
        ".",
        background=BG,
        foreground=FG,
        fieldbackground=FIELD,
        bordercolor=BORDER,
        lightcolor=BG,
        darkcolor=BG,
        troughcolor=BG_DEEP,
        selectbackground=ACCENT,
        selectforeground=SELECT_FG,
        insertcolor=FG,
        focuscolor=ACCENT,
        arrowcolor=FG,
    )
    # clam paints disabled widgets on its own light frame colour; keep them on
    # the dark background and just dim the text.
    style.map(".", foreground=[("disabled", FG_DISABLED)], background=[("disabled", BG)])

    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=FG)
    style.map("TLabel", background=[("disabled", BG)], foreground=[("disabled", FG_DISABLED)])
    style.configure("Hint.TLabel", background=BG, foreground=FG_MUTED)
    style.configure("TLabelframe", background=BG, bordercolor=BORDER, lightcolor=BG, darkcolor=BG)
    style.configure("TLabelframe.Label", background=BG, foreground=FG)

    style.configure(
        "TButton",
        background=BUTTON,
        foreground=FG,
        bordercolor=BORDER,
        lightcolor=BUTTON,
        darkcolor=BUTTON,
        focuscolor=ACCENT,
        padding=(10, 3),
    )
    style.map(
        "TButton",
        background=[("disabled", BG), ("pressed", BUTTON_PRESSED), ("active", BUTTON_ACTIVE)],
        lightcolor=[("pressed", BUTTON_PRESSED), ("active", BUTTON_ACTIVE)],
        darkcolor=[("pressed", BUTTON_PRESSED), ("active", BUTTON_ACTIVE)],
        foreground=[("disabled", FG_DISABLED)],
    )

    field_common = dict(
        fieldbackground=FIELD,
        foreground=FG,
        background=BUTTON,
        bordercolor=BORDER,
        lightcolor=FIELD,
        darkcolor=FIELD,
        insertcolor=FG,
        selectbackground=ACCENT,
        selectforeground=SELECT_FG,
    )
    style.configure("TEntry", **field_common)
    style.map(
        "TEntry",
        fieldbackground=[("disabled", FIELD_DISABLED), ("readonly", FIELD)],
        foreground=[("disabled", FG_DISABLED)],
        bordercolor=[("focus", ACCENT)],
        lightcolor=[("focus", ACCENT)],
    )
    style.configure("TCombobox", arrowcolor=FG, **field_common)
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", FIELD_DISABLED), ("readonly", FIELD)],
        foreground=[("disabled", FG_DISABLED), ("readonly", FG)],
        background=[("disabled", BG), ("active", BUTTON_ACTIVE), ("pressed", BUTTON_PRESSED)],
        arrowcolor=[("disabled", FG_DISABLED)],
        bordercolor=[("focus", ACCENT)],
        lightcolor=[("focus", ACCENT)],
        selectbackground=[("readonly", FIELD), ("!focus", FIELD)],
        selectforeground=[("readonly", FG), ("!focus", FG)],
    )

    style.configure(
        "TCheckbutton",
        background=BG,
        foreground=FG,
        indicatorbackground=FIELD,
        indicatorforeground=SELECT_FG,
        focuscolor=BG,
    )
    style.map(
        "TCheckbutton",
        background=[("active", BG)],
        indicatorbackground=[
            ("disabled", FIELD_DISABLED),
            ("selected", ACCENT),
            ("pressed", BUTTON_PRESSED),
        ],
        foreground=[("disabled", FG_DISABLED)],
    )

    style.configure("TNotebook", background=BG, bordercolor=BORDER, lightcolor=BG, darkcolor=BG)
    style.configure(
        "TNotebook.Tab",
        background=BG_DEEP,
        foreground=FG_MUTED,
        bordercolor=BORDER,
        lightcolor=BG_DEEP,
        darkcolor=BG_DEEP,
        padding=(12, 4),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", BG_RAISED), ("active", BUTTON)],
        foreground=[("selected", FG), ("active", FG)],
        lightcolor=[("selected", BG_RAISED)],
        expand=[("selected", (1, 1, 1, 0))],
    )

    for orient in ("Vertical", "Horizontal"):
        name = f"{orient}.TScrollbar"
        style.configure(
            name,
            background=BUTTON,
            troughcolor=BG_DEEP,
            bordercolor=BG_DEEP,
            lightcolor=BUTTON,
            darkcolor=BUTTON,
            arrowcolor=FG,
            gripcount=0,
        )
        style.map(
            name,
            background=[("pressed", BUTTON_PRESSED), ("active", BUTTON_ACTIVE)],
            arrowcolor=[("disabled", FG_DISABLED)],
        )

    return style
