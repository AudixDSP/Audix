"""Smooth animated stacked widget for seamless page transitions."""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QParallelAnimationGroup, QPropertyAnimation, pyqtSignal
from PyQt6.QtWidgets import QGraphicsOpacityEffect, QStackedWidget, QWidget


class AnimatedStackedWidget(QStackedWidget):
    """QStackedWidget subclass that performs smooth cross-fade transitions between pages."""

    animation_finished = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_animating: bool = False
        self._duration: int = 70  # fast, snappy micro-fade
        self._anim_group: QParallelAnimationGroup | None = None
        self._fade_enabled: bool = True

    def set_fade_enabled(self, enabled: bool) -> None:
        self._fade_enabled = enabled

    def slide_to_index(self, index: int) -> None:
        """Switch to page index with smooth, fast micro-transition."""
        if index == self.currentIndex() or not (0 <= index < self.count()):
            return

        if not self._fade_enabled:
            self.setCurrentIndex(index)
            return

        current_w = self.currentWidget()
        next_w = self.widget(index)
        if current_w is None or next_w is None:
            self.setCurrentIndex(index)
            return

        if (
            self._anim_group is not None
            and not sip.isdeleted(self._anim_group)
            and self._anim_group.state() == QParallelAnimationGroup.State.Running
        ):
            self._anim_group.stop()
            self._cleanup_effects()

        # Prepare opacity effects
        eff_out = QGraphicsOpacityEffect(current_w)
        current_w.setGraphicsEffect(eff_out)
        eff_in = QGraphicsOpacityEffect(next_w)
        next_w.setGraphicsEffect(eff_in)

        # Animate outgoing widget (1.0 -> 0.0)
        anim_out = QPropertyAnimation(eff_out, b"opacity", self)
        anim_out.setDuration(self._duration)
        anim_out.setStartValue(1.0)
        anim_out.setEndValue(0.0)
        anim_out.setEasingCurve(QEasingCurve.Type.OutQuad)

        # Animate incoming widget (0.0 -> 1.0)
        anim_in = QPropertyAnimation(eff_in, b"opacity", self)
        anim_in.setDuration(self._duration)
        anim_in.setStartValue(0.0)
        anim_in.setEndValue(1.0)
        anim_in.setEasingCurve(QEasingCurve.Type.OutQuad)

        self._anim_group = QParallelAnimationGroup(self)
        self._anim_group.addAnimation(anim_out)
        self._anim_group.addAnimation(anim_in)

        # Switch widget underneath and show incoming
        self.setCurrentIndex(index)
        next_w.show()

        anim_group = self._anim_group

        def _on_finished():
            if self._anim_group is anim_group:
                self._anim_group = None
            self._cleanup_effects()
            self.animation_finished.emit()

        self._anim_group.finished.connect(_on_finished)
        self._anim_group.start(QParallelAnimationGroup.DeletionPolicy.DeleteWhenStopped)

    def _cleanup_effects(self) -> None:
        for i in range(self.count()):
            w = self.widget(i)
            if w is not None:
                w.setGraphicsEffect(None)
