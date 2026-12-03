"""Logos de PULPRO, DAS Photonics y em&e: icono, pantalla de arranque, página inicial y barra de estado."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources")


def res(name: str) -> str:
    return os.path.join(RES, name)


def pixmap(name: str, height: int | None = None, width: int | None = None) -> QtGui.QPixmap:
    pm = QtGui.QPixmap(res(name))
    if pm.isNull():
        return pm
    if height:
        return pm.scaledToHeight(height, Qt.SmoothTransformation)
    if width:
        return pm.scaledToWidth(width, Qt.SmoothTransformation)
    return pm


def app_icon() -> QtGui.QIcon:
    return QtGui.QIcon(res("icono_pulpro.png"))


BADGE_CSS = ("QLabel { color: #14161a; background: #ffb347; border-radius: 9px; padding: 2px 10px;"
             " font-weight: bold; font-size: 10pt; }")


def version_badge() -> QtWidgets.QLabel:
    """Etiqueta con la versión actual («Versión beta 1.0»)."""
    from pulpro import VERSION_TEXT
    lab = QtWidgets.QLabel(VERSION_TEXT)
    lab.setStyleSheet(BADGE_CSS)
    lab.setAlignment(Qt.AlignCenter)
    return lab


def _stamp_version(pm: QtGui.QPixmap) -> QtGui.QPixmap:
    """Dibuja la etiqueta de versión en la esquina inferior derecha del logo."""
    from pulpro import VERSION_TEXT
    if pm.isNull():
        return pm
    out = QtGui.QPixmap(pm)
    p = QtGui.QPainter(out)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    f = QtGui.QFont()
    f.setBold(True)
    f.setPointSizeF(max(8.0, out.width() / 42))
    p.setFont(f)
    fm = QtGui.QFontMetrics(f)
    w, h = fm.horizontalAdvance(VERSION_TEXT) + 20, fm.height() + 6
    r = QtCore.QRectF(out.width() - w - 10, out.height() - h - 10, w, h)
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor("#ffb347"))
    p.drawRoundedRect(r, h / 2, h / 2)
    p.setPen(QtGui.QColor("#14161a"))
    p.drawText(r, Qt.AlignCenter, VERSION_TEXT)
    p.end()
    return out


def splash() -> QtWidgets.QSplashScreen:
    pm = _stamp_version(pixmap("logo_pulpro.png", width=440))
    sp = QtWidgets.QSplashScreen(pm, Qt.WindowStaysOnTopHint)
    sp.showMessage("Cargando PULPRO…", Qt.AlignBottom | Qt.AlignHCenter, QtGui.QColor("#9fc5ff"))
    return sp


def company_logos(height: int = 18, spacing: int = 8) -> QtWidgets.QWidget:
    """Logos pequeños de DAS Photonics y em&e (barra de estado y pie de la página inicial)."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(4, 0, 4, 0)
    lay.setSpacing(spacing)
    for name, tip in (("logo_das.png", "DAS Photonics"), ("logo_eme.png", "em&e group")):
        lab = QtWidgets.QLabel()
        lab.setPixmap(pixmap(name, height=height))
        lab.setToolTip(tip)
        lab.setStyleSheet("opacity: 0.8")
        lay.addWidget(lab)
    return w


class StartPage(QtWidgets.QWidget):
    """Página inicial mientras no hay ningún fichero abierto."""

    def __init__(self, main):
        super().__init__()
        self.setObjectName("startPage")
        self.setStyleSheet("#startPage { background: #14161a; } QLabel { color: #c8ccd2; }")
        v = QtWidgets.QVBoxLayout(self)
        v.addStretch(1)
        self.logo = QtWidgets.QLabel()
        self.logo.setAlignment(Qt.AlignCenter)
        self._full = pixmap("logo_pulpro.png")
        v.addWidget(self.logo)
        bh = QtWidgets.QHBoxLayout()
        bh.addStretch(1)
        self.badge = version_badge()
        bh.addWidget(self.badge)
        bh.addStretch(1)
        v.addLayout(bh)
        v.addSpacing(6)
        sub = QtWidgets.QLabel("PULPRO · Pulse Processor · análisis y desentrelazado de pulsos radar")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("font-size: 11pt; color: #9fc5ff")
        v.addWidget(sub)
        h = QtWidgets.QHBoxLayout()
        h.addStretch(1)
        for txt, slot in (("Abrir fichero de pulsos…", main.open_mcm), ("Abrir proyecto…", main.open_project),
                          ("Grabación de demostración", main.open_demo)):
            b = QtWidgets.QPushButton(txt)
            b.setMinimumWidth(190)
            b.setMinimumHeight(30)
            b.clicked.connect(lambda _=False, s=slot: s())
            h.addWidget(b)
        h.addStretch(1)
        v.addSpacing(10)
        v.addLayout(h)
        self.recent = QtWidgets.QLabel("")
        self.recent.setAlignment(Qt.AlignCenter)
        self.recent.setTextFormat(Qt.RichText)
        self.recent.linkActivated.connect(lambda p: main.open_project(p) if p.lower().endswith(".pulpro")
                                          else main.open_mcm(p))
        v.addWidget(self.recent)
        v.addStretch(1)
        foot = QtWidgets.QHBoxLayout()
        foot.addStretch(1)
        foot.addWidget(company_logos(26, 18))
        v.addLayout(foot)

    def set_recent(self, paths: list[str]):
        items = [f"<a href='{p}' style='color:#7fb0ff'>{os.path.basename(p)}</a>" for p in paths if os.path.isfile(p)]
        self.recent.setText(("Recientes: " + " · ".join(items[:6])) if items else "")

    def resizeEvent(self, ev):
        side = max(160, min(self.height() - 200, self.width() - 80, 560))
        if not self._full.isNull():
            self.logo.setPixmap(self._full.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        super().resizeEvent(ev)
