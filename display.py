import tkinter as tk
from tkinter import font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageTk
import config
from attention_monitor import AttentionMonitor, AttentionState

_COLOR_BG = "#0f0f0f"
_COLOR_CARD = "#1a1a1a"
_COLOR_BORDER = "#2a2a2a"
_COLOR_FOCUSED = "#22c55e"
_COLOR_DISTRACTED = "#ef4444"
_COLOR_BTN_START = "#22c55e"
_COLOR_BTN_STOP = "#ef4444"
_COLOR_BTN_STOP_DIM = "#7f1d1d"
_COLOR_TEXT = "#f0f0f0"
_COLOR_MUTED = "#6b7280"


class Display:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title(config.WINDOW_TITLE)
        self.root.configure(bg=_COLOR_BG)
        self.root.resizable(False, False)
        self._tracking = False
        self._on_start_cb = None
        self._on_stop_cb = None
        self._build_ui()

    def _build_ui(self):
        outer = tk.Frame(self.root, bg=_COLOR_BG, padx=16, pady=16)
        outer.pack()

        # Camera preview card
        cam_card = tk.Frame(outer, bg=_COLOR_CARD, bd=0, highlightthickness=1,
                            highlightbackground=_COLOR_BORDER)
        cam_card.pack()

        self._canvas = tk.Label(cam_card, bg="#000000", width=640, height=480)
        self._canvas.pack()

        # Status bar inside card (below camera)
        status_row = tk.Frame(cam_card, bg=_COLOR_CARD, padx=16, pady=10)
        status_row.pack(fill="x")

        self._status_dot = tk.Canvas(status_row, width=12, height=12,
                                     bg=_COLOR_CARD, highlightthickness=0)
        self._status_dot.pack(side="left", padx=(0, 8))
        self._dot_oval = self._status_dot.create_oval(1, 1, 11, 11, fill=_COLOR_MUTED, outline="")

        lbl_font = tkfont.Font(family="Inter", size=11, weight="bold") if "Inter" in tkfont.families() \
                   else tkfont.Font(family="Helvetica", size=11, weight="bold")
        self._status_label = tk.Label(status_row, text="OCZEKIWANIE",
                                      bg=_COLOR_CARD, fg=_COLOR_MUTED,
                                      font=lbl_font)
        self._status_label.pack(side="left")

        self._cooldown_label = tk.Label(status_row, text="",
                                        bg=_COLOR_CARD, fg=_COLOR_MUTED,
                                        font=tkfont.Font(family="Helvetica", size=10))
        self._cooldown_label.pack(side="right")

        # Divider
        tk.Frame(outer, bg=_COLOR_BORDER, height=1).pack(fill="x", pady=(12, 0))

        # Control buttons row
        btn_row = tk.Frame(outer, bg=_COLOR_BG, pady=12)
        btn_row.pack()

        btn_font = tkfont.Font(family="Helvetica", size=11, weight="bold")

        self._btn_start = tk.Button(
            btn_row, text="▶  START TRACKING",
            command=self._handle_start,
            bg=_COLOR_BTN_START, fg="#ffffff",
            activebackground="#16a34a", activeforeground="#ffffff",
            font=btn_font, relief="flat", cursor="hand2",
            padx=20, pady=10, bd=0
        )
        self._btn_start.pack(side="left", padx=(0, 10))

        self._btn_stop = tk.Button(
            btn_row, text="■  STOP",
            command=self._handle_stop,
            bg=_COLOR_BTN_STOP_DIM, fg="#9ca3af",
            activebackground=_COLOR_BTN_STOP, activeforeground="#ffffff",
            font=btn_font, relief="flat", cursor="hand2",
            padx=20, pady=10, bd=0,
            state="disabled"
        )
        self._btn_stop.pack(side="left")

    def set_callbacks(self, on_start, on_stop):
        self._on_start_cb = on_start
        self._on_stop_cb = on_stop

    def _handle_start(self):
        self._tracking = True
        self._btn_start.config(state="disabled", bg="#14532d", fg="#6b7280")
        self._btn_stop.config(state="normal", bg=_COLOR_BTN_STOP, fg="#ffffff")
        if self._on_start_cb:
            self._on_start_cb()

    def _handle_stop(self):
        self._tracking = False
        self._btn_start.config(state="normal", bg=_COLOR_BTN_START, fg="#ffffff")
        self._btn_stop.config(state="disabled", bg=_COLOR_BTN_STOP_DIM, fg="#9ca3af")
        if self._on_stop_cb:
            self._on_stop_cb()

    def render(self, frame: np.ndarray, state: AttentionState, monitor: AttentionMonitor) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = img.resize((640, 480), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        self._canvas.configure(image=photo)
        self._canvas.image = photo  # keep reference

        if self._tracking:
            if state == AttentionState.FOCUSED:
                color = _COLOR_FOCUSED
                text = "PATRZY NA EKRAN"
            else:
                color = _COLOR_DISTRACTED
                text = "ODWROCONY"
        else:
            color = _COLOR_MUTED
            text = "OCZEKIWANIE"

        self._status_dot.itemconfig(self._dot_oval, fill=color)
        self._status_label.config(text=text, fg=color)

        if monitor.is_in_cooldown() and self._tracking:
            remaining = monitor.cooldown_remaining()
            self._cooldown_label.config(text=f"cooldown {remaining:.1f}s")
        else:
            self._cooldown_label.config(text="")

    def render_idle(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = img.resize((640, 480), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        self._canvas.configure(image=photo)
        self._canvas.image = photo

    def update(self):
        self.root.update()

    def is_running(self) -> bool:
        try:
            return bool(self.root.winfo_exists())
        except Exception:
            return False
