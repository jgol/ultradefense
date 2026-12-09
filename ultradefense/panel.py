from __future__ import annotations

import threading
from typing import Callable

import objc
import AppKit
from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSAttributedString,
    NSBackingStoreBuffered,
    NSBaselineOffsetAttributeName,
    NSButton,
    NSColor,
    NSFont,
    NSFontAttributeName,
    NSForegroundColorAttributeName,
    NSMenu,
    NSMutableAttributedString,
    NSMutableParagraphStyle,
    NSPanel,
    NSParagraphStyleAttributeName,
    NSPasteboard,
    NSPasteboardTypeString,
    NSScreen,
    NSScrollView,
    NSTextField,
    NSTextTab,
    NSTextView,
    NSBezierPath,
    NSCursor,
    NSEvent,
    NSView,
    NSViewHeightSizable,
    NSViewMaxXMargin,
    NSViewMaxYMargin,
    NSViewMinXMargin,
    NSViewMinYMargin,
    NSViewWidthSizable,
    NSVisualEffectView,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
    NSWindowStyleMaskResizable,
)
from Foundation import NSMakeRect, NSObject
from PyObjCTools import AppHelper

FLOATING_LEVEL = getattr(AppKit, "NSFloatingWindowLevel", 3)
JOIN_ALL_SPACES = getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllSpaces", 1 << 0)
FULLSCREEN_AUX = getattr(AppKit, "NSWindowCollectionBehaviorFullScreenAuxiliary", 1 << 8)
WEIGHT_MEDIUM = getattr(AppKit, "NSFontWeightMedium", 0.23)
WEIGHT_REGULAR = getattr(AppKit, "NSFontWeightRegular", 0.0)
MATERIAL_HUD = 13            # NSVisualEffectMaterialHUDWindow
BLEND_BEHIND = 0             # NSVisualEffectBlendingModeBehindWindow
STATE_ACTIVE = 1             # NSVisualEffectStateActive
KEY_DOWN = getattr(AppKit, "NSEventTypeKeyDown", 10)
MOD_CMD = getattr(AppKit, "NSEventModifierFlagCommand", 1 << 20)
MOD_SHIFT = getattr(AppKit, "NSEventModifierFlagShift", 1 << 17)
MOD_CTRL = getattr(AppKit, "NSEventModifierFlagControl", 1 << 18)
MOD_OPT = getattr(AppKit, "NSEventModifierFlagOption", 1 << 19)
MOD_MASK = getattr(AppKit, "NSEventModifierFlagDeviceIndependentFlagsMask", 0xFFFF0000)
EDIT_KEYS = {"v": "paste:", "c": "copy:", "x": "cut:", "a": "selectAll:", "z": "undo:"}


def _hex(h: str, a: float = 1.0):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, a)


TINT = _hex("#0E1116", 0.88)  # spec QA gate: deeper tint when the backdrop is light
CUE = _hex("#F2F4F7")
DIM = _hex("#94A3B8")
ACCENT = _hex("#5EB1FF")
LISTEN = _hex("#3ECF8E")
AMBER = _hex("#E9A63F")
PAUSED = _hex("#6B7280")
STALE = _hex("#F2F4F7", 0.40)
WHITE = _hex("#FFFFFF")
FIELD_FILL = NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, 0.06)
BORDER = NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, 0.10)

# layout (points)
HIST_Q = DIM.colorWithAlphaComponent_(0.80)
HIST_C = CUE.colorWithAlphaComponent_(0.62)
HIST_B = DIM.colorWithAlphaComponent_(0.62)

PAD = 20
TOP_PAD = 10
STATUS_H = 18
Q_H = 36           # two lines of 13 pt
BAR_H = 34
BOTTOM_PAD = 8
GAP = 8


def _para(line_height: float = 0.0, spacing: float = 6.0, head_indent: float = 0.0, tab: float = 0.0):
    para = NSMutableParagraphStyle.alloc().init()
    if line_height:
        para.setMinimumLineHeight_(line_height)
        para.setMaximumLineHeight_(line_height)
    para.setParagraphSpacing_(spacing)
    if head_indent:
        para.setHeadIndent_(head_indent)
        para.setFirstLineHeadIndent_(0.0)
    if tab:
        para.setTabStops_([NSTextTab.alloc().initWithType_location_(0, tab)])
    return para


def _attr(text: str, size: float, color, weight: float = WEIGHT_REGULAR, para=None, baseline: float = 0.0):
    attrs = {
        NSFontAttributeName: NSFont.systemFontOfSize_weight_(size, weight),
        NSForegroundColorAttributeName: color,
        NSParagraphStyleAttributeName: para or _para(),
    }
    if baseline:
        attrs[NSBaselineOffsetAttributeName] = baseline
    return NSAttributedString.alloc().initWithString_attributes_(text, attrs)


def shown_text(state: dict) -> str:
    """The answers on the panel as plain text, newest first, in the Q&A notes format
    (## Q: question / - cue) so a pasted block in corpus/notes feeds `bank --from-notes`."""
    items = []
    if state.get("cues") and not state.get("stale"):
        items.append({"question": state.get("question", ""), "cues": state.get("cues", [])})
    items += list(state.get("history", []))
    blocks = []
    for item in items:
        cues = [str(c).strip() for c in item.get("cues", []) if str(c).strip()]
        if not cues:
            continue
        q = " ".join(str(item.get("question", "")).split())
        head = f"## Q: {q}\n" if q else ""
        blocks.append(head + "\n".join(f"- {c}" for c in cues))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


class _ResizeGrip(NSView):
    """Bottom-right corner handle: dragging it resizes the panel while the top-left corner stays put."""

    panel_owner = None

    def mouseDownCanMoveWindow(self):
        return False

    def resetCursorRects(self):
        self.addCursorRect_cursor_(self.bounds(), NSCursor.crosshairCursor())

    def drawRect_(self, rect):
        DIM.colorWithAlphaComponent_(0.75).setStroke()
        w = self.bounds().size.width
        for k in (4.0, 8.0, 12.0):
            p = NSBezierPath.bezierPath()
            p.setLineWidth_(1.0)
            p.moveToPoint_((w - k, 1.0))
            p.lineToPoint_((w - 1.0, k))
            p.stroke()

    def mouseDown_(self, event):
        loc = NSEvent.mouseLocation()
        self._start = (float(loc.x), float(loc.y))
        f = self.window().frame()
        self._frame0 = (float(f.origin.x), float(f.origin.y), float(f.size.width), float(f.size.height))

    def mouseDragged_(self, event):
        loc = NSEvent.mouseLocation()
        if self.panel_owner is not None:
            self.panel_owner.resize_from(self._frame0, float(loc.x) - self._start[0], float(loc.y) - self._start[1])


class _DragTextView(NSTextView):
    """Read-only text that lets the window be dragged from anywhere; right-click offers Copy."""

    context_menu = None

    def mouseDownCanMoveWindow(self):
        return True

    def menuForEvent_(self, event):
        if self.context_menu is not None:
            return self.context_menu
        return objc.super(_DragTextView, self).menuForEvent_(event)


class _KeyPanel(NSPanel):
    """A borderless panel refuses keyboard focus by default. Allow it only while the rehearsal field is shown,
    so clicking the buttons or dragging never pulls the keyboard away from the meeting app."""

    allow_key = False

    def canBecomeKeyWindow(self):
        return bool(self.allow_key)

    def canBecomeMainWindow(self):
        return False

    def sendEvent_(self, event):
        # An accessory app has no Edit menu, so nothing turns ⌘V/⌘C/⌘X/⌘A/⌘Z into paste:/copy:/… for the
        # field; route them to the first responder (the field editor while typing) ourselves.
        if event.type() == KEY_DOWN:
            flags = int(event.modifierFlags()) & MOD_MASK
            if flags & MOD_CMD and not flags & (MOD_CTRL | MOD_OPT):
                key = str(event.charactersIgnoringModifiers() or "").lower()
                sel = "redo:" if (key == "z" and flags & MOD_SHIFT) else EDIT_KEYS.get(key)
                responder = self.firstResponder()
                if sel and responder is not None and responder.tryToPerform_with_(sel, None):
                    return
        objc.super(_KeyPanel, self).sendEvent_(event)


class _Controller(NSObject):
    def init(self):
        self = objc.super(_Controller, self).init()
        if self is None:
            return None
        self.callbacks = {}
        return self

    def answerNow_(self, sender):
        self._fire("force")

    def clearAll_(self, sender):
        self._fire("clear")

    def togglePause_(self, sender):
        self._fire("pause")

    def toggleRehearse_(self, sender):
        self._fire("rehearse")

    def quit_(self, sender):
        self._fire("quit")

    def restartAudio_(self, sender):
        self._fire("restart")

    def copyAnswer_(self, sender):
        self._fire("copy")

    def submit_(self, sender):
        text = str(sender.stringValue()).strip()
        if text:
            sender.setStringValue_("")
            self._fire("submit", text)

    def control_textView_doCommandBySelector_(self, control, text_view, selector):
        if str(selector) == "cancelOperation:":
            self._fire("clear")
            return True
        return False

    @objc.python_method
    def _fire(self, name: str, *args) -> None:
        cb = self.callbacks.get(name)
        if cb:
            try:
                cb(*args)
            except Exception as exc:  # never let a callback kill the UI thread
                print(f"panel callback {name} failed: {exc}")



def _quoted(text: str, limit: int = 180) -> str:
    """The heard words in quotes; a follow-up's arrow stays outside them: ↳ “why is that?”"""
    q = " ".join(str(text or "").split())
    arrow = ""
    if q.startswith("↳"):
        arrow, q = "↳ ", q[1:].strip()
    if len(q) > limit:
        q = "…" + q[-(limit - 2):]
    return f"{arrow}“{q}”"

class Panel:
    """Borderless, always-on-top, non-activating glass panel. Build and run on the main thread; update from any thread."""

    def __init__(self, cfg):
        self.cue_size = float(cfg.get("panel.font_size", 22))
        self.width = int(cfg.get("panel.width", 600))
        self.height = int(cfg.get("panel.height", 500))
        self.rest_alpha = float(cfg.get("panel.opacity", 0.86))
        self.position = str(cfg.get("panel.position", "bottom-right"))
        self.show_question = bool(cfg.get("panel.show_question", True))
        self.max_slots = int(cfg.get("answer.max_cues", 5))
        self.history_n = int(cfg.get("panel.history", 3))
        self.callbacks: dict[str, Callable] = {}
        self.state = {
            "status": "starting…",
            "question": "",
            "slide": "",         # "Slide 14 · title": the deck page to flip to for this question
            "cues": [],          # complete cue lines, top-down, immutable once shown
            "stale": False,      # cues belong to the previous question; dim until replaced
            "pending": False,    # more cues are coming
            "error": "",
            "paused": False,
            "hearing": False,
            "answering": False,
            "dimmed": False,
            "history": [],       # previous answered blocks, newest first: {"question", "cues"}
        }
        self._lock = threading.Lock()
        self._scheduled = False
        self._built = False
        self._shown_key = None

    # ---- public API (thread-safe) -------------------------------------------------
    def update(self, **kwargs) -> None:
        if "status" in kwargs and isinstance(kwargs["status"], str):
            kwargs["status"] = kwargs["status"].lstrip("● ").strip()
        archive = bool(kwargs.pop("archive", False))
        with self._lock:
            changed = archive and self._archive_locked(kwargs.get("question", ""))
            changed = changed or any(self.state.get(k) != v for k, v in kwargs.items())
            self.state.update(kwargs)
            if not changed or self._scheduled or not self._built:
                return  # nothing new to draw: the audio loop reports "hearing"/"dimmed" many times a second
            self._scheduled = True
        AppHelper.callAfter(self._render)

    def _archive_locked(self, new_question: str) -> bool:
        """Move the current answered block below before a different question takes the top. Caller holds the lock."""
        cur_q, cur_cues = self.state["question"], list(self.state["cues"])
        if self.history_n <= 0 or not cur_cues or not cur_q or cur_q.strip() == (new_question or "").strip():
            return False
        hist = [{"question": cur_q, "cues": cur_cues}] + list(self.state["history"])
        self.state["history"] = hist[: self.history_n]
        self.state["cues"] = []
        self.state["stale"] = False
        return True

    def append_cues(self, delta: str) -> None:  # legacy path: one more cue line
        with self._lock:
            self.state["cues"] = list(self.state["cues"]) + [delta.strip()]
            if self._scheduled or not self._built:
                return
            self._scheduled = True
        AppHelper.callAfter(self._render)

    def run(self) -> None:
        self._build()
        AppHelper.runEventLoop(installInterrupt=True)

    def stop(self) -> None:
        AppHelper.callAfter(AppHelper.stopEventLoop)

    def copy_shown(self) -> None:
        """Put the answers on the panel on the clipboard (Copy button, right-click on the cues)."""
        def _do() -> None:
            with self._lock:
                text = shown_text(self.state)
            if not text:
                return
            pb = NSPasteboard.generalPasteboard()
            pb.clearContents()
            pb.setString_forType_(text, NSPasteboardTypeString)
            self._set_button(self.copy_btn, "Copied", CUE)
            AppHelper.callLater(1.5, lambda: self._set_button(self.copy_btn, "Copy", DIM))
        AppHelper.callAfter(_do)

    def toggle_rehearse(self) -> None:
        def _do() -> None:
            show = self.field.isHidden()
            self.field.setHidden_(not show)
            self._set_button(self.rehearse_btn, "Done" if show else "Rehearse", DIM)
            self.panel.allow_key = show
            if show:
                self.panel.makeKeyAndOrderFront_(None)
                self.panel.makeFirstResponder_(self.field)
            else:
                self.panel.makeFirstResponder_(None)
                if self.panel.isKeyWindow():
                    # hand the keyboard back to the app that had it; the panel stays on screen
                    self.panel.orderOut_(None)
                    self.panel.orderFrontRegardless()
        AppHelper.callAfter(_do)

    # ---- construction (main thread) -----------------------------------------------
    def _build(self) -> None:
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
        self.controller = _Controller.alloc().init()
        self.callbacks.setdefault("rehearse", self.toggle_rehearse)
        self.callbacks.setdefault("copy", self.copy_shown)
        self.controller.callbacks = self.callbacks

        W, H = self.width, self.height
        screen = NSScreen.mainScreen().visibleFrame()
        margin = 16
        x = screen.origin.x + (margin if "left" in self.position else screen.size.width - W - margin)
        y = screen.origin.y + (margin if "bottom" in self.position else screen.size.height - H - margin)
        mask = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel | NSWindowStyleMaskResizable
        panel = _KeyPanel.alloc().initWithContentRect_styleMask_backing_defer_(NSMakeRect(x, y, W, H), mask, NSBackingStoreBuffered, False)
        panel.allow_key = False
        panel.setTitle_("Ultradefense")
        # remember the dragged position per configured size, so a size change in config applies cleanly
        autosave = f"UltradefensePanel-{self.width}x{self.height}"
        panel.setFrameAutosaveName_(autosave)
        panel.setFrameUsingName_(autosave)
        panel.setReleasedWhenClosed_(False)
        panel.setFloatingPanel_(True)
        panel.setLevel_(FLOATING_LEVEL)
        panel.setHidesOnDeactivate_(False)
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setMovableByWindowBackground_(True)
        panel.setCollectionBehavior_(JOIN_ALL_SPACES | FULLSCREEN_AUX)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setMinSize_((420.0, 300.0))
        panel.setAlphaValue_(self.rest_alpha)
        try:
            panel.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        W, H = int(panel.frame().size.width), int(panel.frame().size.height)

        # glass background: HUD material behind the window, under a dark tint, rounded with a hairline border
        glass = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        glass.setMaterial_(MATERIAL_HUD)
        glass.setBlendingMode_(BLEND_BEHIND)
        glass.setState_(STATE_ACTIVE)
        glass.setWantsLayer_(True)
        glass.layer().setCornerRadius_(12.0)
        glass.layer().setMasksToBounds_(True)
        glass.layer().setBorderWidth_(1.0)
        glass.layer().setBorderColor_(BORDER.CGColor())
        panel.setContentView_(glass)
        tint = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        tint.setWantsLayer_(True)
        tint.layer().setBackgroundColor_(TINT.CGColor())
        tint.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        glass.addSubview_(tint)
        content = glass

        # status row
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(PAD, H - TOP_PAD - STATUS_H, W - 2 * PAD - 52, STATUS_H))
        self.status.setAutoresizingMask_(NSViewWidthSizable | NSViewMinYMargin)
        content.addSubview_(self.status)
        self.quit_btn = self._text_button("×", "quit:", NSMakeRect(W - PAD - 16, H - TOP_PAD - STATUS_H - 2, 18, 22), content, DIM, 15)
        self.quit_btn.setAutoresizingMask_(NSViewMinXMargin | NSViewMinYMargin)
        self.restart_btn = self._text_button("↻", "restartAudio:", NSMakeRect(W - PAD - 44, H - TOP_PAD - STATUS_H - 2, 24, 22), content, DIM, 14)
        self.restart_btn.setAutoresizingMask_(NSViewMinXMargin | NSViewMinYMargin)
        self.restart_btn.setToolTip_("Rebuild the audio tap")

        # question line (two lines max)
        q_top = H - TOP_PAD - STATUS_H - 6
        self.question = NSTextField.wrappingLabelWithString_("")
        self.question.setFrame_(NSMakeRect(PAD, q_top - Q_H, W - 2 * PAD, Q_H))
        self.question.setMaximumNumberOfLines_(2)
        self.question.setLineBreakMode_(3)  # truncate the head: the operative clause of a question comes last
        self.question.setAutoresizingMask_(NSViewWidthSizable | NSViewMinYMargin)
        self.question.setSelectable_(False)
        content.addSubview_(self.question)

        # cue block
        cue_bottom = BOTTOM_PAD + BAR_H + GAP
        cue_top = q_top - Q_H - GAP
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(PAD - 2, cue_bottom, W - 2 * PAD + 4, cue_top - cue_bottom))
        scroll.setHasVerticalScroller_(True)
        scroll.setAutohidesScrollers_(True)
        scroll.setBorderType_(0)
        scroll.setDrawsBackground_(False)
        scroll.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        tv = _DragTextView.alloc().initWithFrame_(NSMakeRect(0, 0, W - 2 * PAD + 4, cue_top - cue_bottom))
        tv.setEditable_(False)
        tv.setSelectable_(False)
        tv.setRichText_(True)
        tv.setDrawsBackground_(False)
        tv.setTextContainerInset_((2.0, 0.0))
        tv.setMinSize_((0.0, 0.0))
        tv.setMaxSize_((1.0e7, 1.0e7))
        tv.setVerticallyResizable_(True)
        tv.setHorizontallyResizable_(False)
        tv.setAutoresizingMask_(NSViewWidthSizable)
        tv.textContainer().setContainerSize_((W - 2 * PAD + 4, 1.0e7))
        tv.textContainer().setWidthTracksTextView_(True)
        scroll.setDocumentView_(tv)
        content.addSubview_(scroll)
        self.textview = tv
        menu = NSMenu.alloc().initWithTitle_("")
        item = menu.addItemWithTitle_action_keyEquivalent_("Copy answers", "copyAnswer:", "")
        item.setTarget_(self.controller)
        tv.context_menu = menu
        self.rule = NSView.alloc().initWithFrame_(NSMakeRect(11, cue_bottom, 3, cue_top - cue_bottom))
        self.rule.setWantsLayer_(True)
        self.rule.layer().setBackgroundColor_(ACCENT.CGColor())
        self.rule.layer().setCornerRadius_(1.5)
        self.rule.setAutoresizingMask_(NSViewHeightSizable | NSViewMaxXMargin)
        self.rule.setHidden_(True)
        content.addSubview_(self.rule)

        # bottom bar: Rehearse (left, dim) · field (hidden) · Answer now · Copy · Clear · Pause (right)
        bar_y = BOTTOM_PAD
        bw = {"answer": 92, "copy": 52, "clear": 52, "pause": 58, "rehearse": 72}
        pause_x = W - PAD - bw["pause"]
        clear_x = pause_x - 4 - bw["clear"]
        copy_x = clear_x - 4 - bw["copy"]
        answer_x = copy_x - 4 - bw["answer"]
        self.rehearse_btn = self._text_button("Rehearse", "toggleRehearse:", NSMakeRect(PAD - 6, bar_y + 6, bw["rehearse"], 28), content, DIM, 13)
        self.rehearse_btn.setAutoresizingMask_(NSViewMaxYMargin)
        self.field = NSTextField.alloc().initWithFrame_(NSMakeRect(PAD + bw["rehearse"], bar_y + 5, answer_x - 8 - (PAD + bw["rehearse"]), 30))
        self.field.setPlaceholderString_("type a question to rehearse")
        self.field.setFont_(NSFont.systemFontOfSize_(13))
        self.field.setTextColor_(CUE)
        self.field.setBezeled_(False)
        self.field.setDrawsBackground_(True)
        self.field.setBackgroundColor_(FIELD_FILL)
        self.field.setWantsLayer_(True)
        self.field.layer().setCornerRadius_(8.0)
        self.field.setFocusRingType_(1)  # none
        self.field.setTarget_(self.controller)
        self.field.setAction_("submit:")
        self.field.setDelegate_(self.controller)
        self.field.setAutoresizingMask_(NSViewWidthSizable | NSViewMaxYMargin)
        self.field.setHidden_(True)
        content.addSubview_(self.field)
        self.answer_btn = self._text_button("Answer now", "answerNow:", NSMakeRect(answer_x, bar_y + 6, bw["answer"], 28), content, CUE, 13)
        self.copy_btn = self._text_button("Copy", "copyAnswer:", NSMakeRect(copy_x, bar_y + 6, bw["copy"], 28), content, DIM, 13)
        self.copy_btn.setToolTip_("Copy the answers shown, as Q&A notes")
        self.clear_btn = self._text_button("Clear", "clearAll:", NSMakeRect(clear_x, bar_y + 6, bw["clear"], 28), content, DIM, 13)
        self.pause_btn = self._text_button("Pause", "togglePause:", NSMakeRect(pause_x, bar_y + 6, bw["pause"], 28), content, DIM, 13)
        for b in (self.answer_btn, self.copy_btn, self.clear_btn, self.pause_btn):
            b.setAutoresizingMask_(NSViewMinXMargin | NSViewMaxYMargin)
        self.grip = _ResizeGrip.alloc().initWithFrame_(NSMakeRect(W - 17, 3, 14, 14))
        self.grip.panel_owner = self
        self.grip.setAutoresizingMask_(NSViewMinXMargin | NSViewMaxYMargin)
        self.grip.setToolTip_("Drag to resize")
        content.addSubview_(self.grip)

        panel.orderFrontRegardless()
        self.panel = panel
        with self._lock:
            self._built = True
        self._render()

    def resize_from(self, frame0, dx: float, dy: float) -> None:
        """Resize so the bottom-right corner follows the mouse by (dx, dy) from frame0; the top-left corner stays.
        The frame autosave keeps the new size for the next launch."""
        x0, y0, w0, h0 = frame0
        mn = self.panel.minSize()
        w = max(float(mn.width), w0 + dx)
        h = max(float(mn.height), h0 - dy)
        self.panel.setFrame_display_(NSMakeRect(x0, y0 + h0 - h, w, h), True)

    def _text_button(self, title: str, action: str, frame, parent, color, size: float):
        btn = NSButton.alloc().initWithFrame_(frame)
        btn.setBordered_(False)
        btn.setTarget_(self.controller)
        btn.setAction_(action)
        self._set_button(btn, title, color, size)
        parent.addSubview_(btn)
        return btn

    @staticmethod
    def _set_button(btn, title: str, color, size: float = 13) -> None:
        para = NSMutableParagraphStyle.alloc().init()
        para.setAlignment_(2)  # center
        btn.setAttributedTitle_(
            NSAttributedString.alloc().initWithString_attributes_(
                title,
                {NSFontAttributeName: NSFont.systemFontOfSize_weight_(size, WEIGHT_MEDIUM), NSForegroundColorAttributeName: color, NSParagraphStyleAttributeName: para},
            )
        )

    # ---- rendering (main thread) --------------------------------------------------
    def _render(self) -> None:
        with self._lock:
            s = dict(self.state)
            self._scheduled = False

        # question line
        if s["paused"]:
            self.question.setAttributedStringValue_(_attr("Paused", 13, DIM))
        elif s["question"] and self.show_question:
            self.question.setAttributedStringValue_(_attr(_quoted(s["question"]), 13, DIM))
        else:
            self.question.setAttributedStringValue_(_attr("", 13, DIM))

        # cues: hanging bullets on a fixed line grid that scales with the cue size
        ms = NSMutableAttributedString.alloc().init()
        ind = round(self.cue_size * 1.2)
        cue_para = _para(line_height=round(self.cue_size * 1.3), spacing=round(self.cue_size * 0.45), head_indent=ind, tab=ind)
        cue_color = STALE if s["stale"] else CUE
        bullet_color = STALE if s["stale"] else DIM
        if s.get("slide") and not s["paused"]:
            ms.appendAttributedString_(_attr(f"▶ {s['slide']}\n", self.cue_size - 1, ACCENT, WEIGHT_MEDIUM, cue_para))
        for line in list(s["cues"])[: self.max_slots]:
            ms.appendAttributedString_(_attr("•\t", self.cue_size, bullet_color, WEIGHT_MEDIUM, cue_para))
            ms.appendAttributedString_(_attr(line + "\n", self.cue_size, cue_color, WEIGHT_MEDIUM, cue_para))
        if s["pending"] and len(s["cues"]) < self.max_slots:
            ms.appendAttributedString_(_attr("▎\n", self.cue_size, ACCENT, WEIGHT_MEDIUM, cue_para))
        if s["history"]:
            hs = max(11.0, float(round(self.cue_size * 0.87)))
            hind = round(hs * 1.2)
            h_para = _para(line_height=round(hs * 1.3), spacing=round(hs * 0.35), head_indent=hind, tab=hind)
            q_para = _para(line_height=round(hs * 1.3), spacing=round(hs * 0.3))
            q_para.setParagraphSpacingBefore_(float(round(self.cue_size * 1.1)))
            for item in s["history"]:
                ms.appendAttributedString_(_attr(_quoted(item.get("question", "")) + "\n", hs - 1, HIST_Q, WEIGHT_REGULAR, q_para))
                for line in item.get("cues", []):
                    ms.appendAttributedString_(_attr("•\t", hs, HIST_B, WEIGHT_MEDIUM, h_para))
                    ms.appendAttributedString_(_attr(line + "\n", hs, HIST_C, WEIGHT_MEDIUM, h_para))
        if not s["cues"] and not s["pending"] and not s["question"] and not s["paused"] and not s["history"]:
            ms.appendAttributedString_(_attr("Listening.\n", self.cue_size - 2, DIM, WEIGHT_REGULAR, _para(spacing=6)))
        self.textview.textStorage().setAttributedString_(ms)
        key = (s["question"], s.get("slide"), tuple(s["cues"]), s["pending"], len(s["history"]), s["paused"])
        if key != self._shown_key:
            self._shown_key = key
            self.textview.scrollRangeToVisible_((0, 0))
        self.rule.setHidden_(not s["answering"])

        # status row: the dot carries the state
        if s["paused"]:
            dot, dot_color, text = "○", PAUSED, "paused"
        elif s["error"]:
            dot, dot_color, text = "●", AMBER, s["error"]
        elif s["answering"]:
            dot, dot_color, text = "●", ACCENT, s["status"]
        elif s["hearing"]:
            dot, dot_color, text = "●", WHITE, s["status"]
        else:
            dot, dot_color, text = "●", LISTEN, s["status"]
        row = NSMutableAttributedString.alloc().init()
        row.appendAttributedString_(_attr(dot, 9, dot_color, WEIGHT_REGULAR, None, 1.5))
        row.appendAttributedString_(_attr("  " + text, 13, AMBER if s["error"] else DIM))
        self.status.setAttributedStringValue_(row)
        self._set_button(self.pause_btn, "Resume" if s["paused"] else "Pause", DIM)

        active = (s["hearing"] or s["answering"] or bool(s["cues"])) and not s["paused"]
        alpha = 0.7 if s["dimmed"] and not s["answering"] else (1.0 if active else self.rest_alpha)
        if abs(self.panel.alphaValue() - alpha) > 0.01:
            self.panel.animator().setAlphaValue_(alpha)
