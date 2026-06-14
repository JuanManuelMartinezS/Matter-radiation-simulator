import cmath
import numpy as np

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import (
    QColor, QPainter, QPen, QBrush,
    QRadialGradient, QFont
)
from PyQt6.QtWidgets import QWidget

import physics.waves as _waves
from physics.waves import (
    onda_incidente,
    onda_emitida,
    onda_resultante,
    amplitud_oscilacion,
    _escalar_amplitud,
    _escalar_amplitud_con_atomo,
    phi_emision,
)

A1 = 50.0
MAX_OSC_PX      = 40.0
UMBRAL_RESONANCIA = 0.01


def _en_resonancia(atomo):
    return abs(atomo.omega_r - _waves.OMEGA_L) / _waves.OMEGA_L < UMBRAL_RESONANCIA


def _offset_atomo(t, atomo):
    """Desplazamiento vertical del átomo en px: A_x_vis · cos(ωl·t)."""
    A_x_fis = amplitud_oscilacion(atomo)
    A_x_vis = _escalar_amplitud_con_atomo(A_x_fis, atomo)
    A_norm  = float(np.clip(A_x_vis / 120.0 * MAX_OSC_PX,
                            -MAX_OSC_PX, MAX_OSC_PX))
    return A_norm * np.cos(_waves.OMEGA_L * t)


def _onda_phase_kick(x, t, phase_acum):
    return A1 * np.sin(_waves.K_1 * x - _waves.OMEGA_L * t + phase_acum)


def wavelength_to_rgb(wavelength_nm):
    """
    Convierte una longitud de onda (nm) a un color RGB del espectro visible.
    Basado en el algoritmo estándar de conversión físico-visual.
    
    Entrada: wavelength_nm (float) - longitud de onda en nanómetros (380-750 nm aprox)
    Salida: tupla (R, G, B) con valores 0-255
    """
    wl = float(wavelength_nm)
    
    # Determinar componentes RGB basado en la región del espectro
    if wl < 380:
        r, g, b = 0.5, 0, 1.0  # UV muy lejano → violeta profundo
    elif wl < 440:
        # Violeta a azul
        r = -(wl - 440) / (440 - 380)
        g = 0.0
        b = 1.0
    elif wl < 490:
        # Azul a cian
        r = 0.0
        g = (wl - 440) / (490 - 440)
        b = 1.0
    elif wl < 510:
        # Cian a verde
        r = 0.0
        g = 1.0
        b = -(wl - 510) / (510 - 490)
    elif wl < 580:
        # Verde a amarillo
        r = (wl - 510) / (580 - 510)
        g = 1.0
        b = 0.0
    elif wl < 645:
        # Amarillo a rojo
        r = 1.0
        g = -(wl - 645) / (645 - 580)
        b = 0.0
    else:
        # Rojo a infrarrojo
        r = 1.0
        g = 0.0
        b = 0.0
    
    # Factor de intensidad (el ojo ve mejor el verde)
    if wl < 380 or wl > 750:
        factor = 0.3  # Fuera del rango visible óptimo
    elif wl < 420 or wl > 700:
        factor = 0.3
    else:
        factor = 1.0
    
    # Normalizar y aplicar intensidad
    r = int(np.clip(r * factor * 255, 0, 255))
    g = int(np.clip(g * factor * 255, 0, 255))
    b = int(np.clip(b * factor * 255, 0, 255))
    
    return r, g, b


# ================================================================
# ÁTOMO ANIMADO — compartido por los tres paneles
# ================================================================

def _dibujar_atomo_animado(painter, cx, cy, t, atomo, nombre="", radio=16):
    offset  = int(_offset_atomo(t, atomo))
    cy_anim = cy + offset
    R = radio

    # Guía de recorrido
    painter.setPen(QPen(QColor(255, 200, 100, 50), 1))
    painter.drawLine(cx, cy - int(MAX_OSC_PX) - R,
                     cx, cy + int(MAX_OSC_PX) + R)

    # Cuerpo
    grad = QRadialGradient(QPointF(cx - 4, cy_anim - 4), R)
    grad.setColorAt(0.0, QColor(160, 210, 255, 200))
    grad.setColorAt(0.6, QColor( 60, 130, 220, 160))
    grad.setColorAt(1.0, QColor( 20,  60, 160, 100))
    painter.setBrush(QBrush(grad))
    painter.setPen(QPen(QColor(120, 180, 255, 180), 1))
    painter.drawEllipse(cx - R, cy_anim - R, R * 2, R * 2)

    # Núcleo
    r_c = max(3, R // 4)
    painter.setBrush(QBrush(QColor(255, 220, 120, 230)))
    painter.setPen(QPen(QColor(255, 180, 60, 200), 1))
    painter.drawEllipse(cx - r_c, cy_anim - r_c, r_c * 2, r_c * 2)

    if nombre:
        painter.setPen(QColor("#999999"))
        font = QFont(); font.setPointSize(8)
        painter.setFont(font)
        painter.drawText(cx - len(nombre) * 5,
                         cy + int(MAX_OSC_PX) + R + 14, nombre)


# Alias usado por field_canvas
_dibujar_atomo_estatico = _dibujar_atomo_animado


class WaveCanvas(QWidget):
    """
    Canvas principal de ondas.
    No tiene timer propio — lee self.reloj.t en cada paintEvent.
    """

    def __init__(self, atomo, reloj, n_atomos=1):
        super().__init__()
        self.atomo      = atomo
        self.reloj      = reloj          # RelojGlobal compartido
        self.n_atomos   = n_atomos
        self.phase_kick = 0.8
        self.wave_mode  = "incidente_resultante"
        self.dx         = 50e-9
        
        # Color dinámico basado en la longitud de onda
        self.wave_color_rgb = wavelength_to_rgb(500)  # Inicialmente 500 nm (verde)
        self.wave_color = QColor(*self.wave_color_rgb)

        reloj.suscribir(self)

    # ── Propiedades que delegan en el reloj ──────────────────
    @property
    def t(self):
        return self.reloj.t

    def start(self):
        self.reloj.start()

    def pause(self):
        self.reloj.pause()

    def set_n_atomos(self, n):
        self.n_atomos = max(1, int(n))
        self.update()

    def set_phase_kick(self, value):
        self.phase_kick = float(value)
        self.update()

    def set_wave_mode(self, mode):
        self.wave_mode = mode
        self.update()

    def set_wavelength_color(self, wavelength_nm):
        """Actualiza el color de las ondas basado en la longitud de onda en nm."""
        self.wave_color_rgb = wavelength_to_rgb(wavelength_nm)
        self.wave_color = QColor(*self.wave_color_rgb)
        self.update()

    def sample_x(self):
        width = self.width()
        if width <= 0:
            return 0.0
        return (width // 2 + 100) * self.dx

    def _posiciones_atomos_px(self, width):
        if self.n_atomos == 1:
            return [width // 2]
        margen = width // 6
        zona   = width - margen
        paso   = zona / self.n_atomos
        return [int(margen + paso * (i + 0.5)) for i in range(self.n_atomos)]

    # ----------------------------------------------------------
    # paintEvent
    # ----------------------------------------------------------

    def paintEvent(self, event):
        painter  = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width    = self.width()
        height   = self.height()
        centro_y = height // 2
        t        = self.reloj.t          # único punto de lectura del tiempo

        painter.fillRect(self.rect(), QColor("#101010"))
        painter.setPen(QPen(QColor("#404040"), 1))
        painter.drawLine(0, centro_y, width, centro_y)

        res = _en_resonancia(self.atomo)

        if self.wave_mode == "phase_kick":
            self._paint_phase_kick(painter, width, centro_y, t, res)
        elif self.wave_mode == "incidente_resultante":
            self._paint_multicapa(painter, width, centro_y, t, res)
        else:
            self._paint_modo_unico(painter, width, centro_y, t, res)

        self._paint_leyenda(painter, res)

    # ----------------------------------------------------------
    # Absorción
    # ----------------------------------------------------------

    def _paint_absorcion(self, painter, x_px, width, height):
        painter.fillRect(x_px, 0, width - x_px, height, QColor(180, 20, 20, 35))
        painter.setPen(QPen(QColor(255, 60, 60, 200), 2))
        painter.drawLine(x_px, 0, x_px, height)
        font = QFont(); font.setPointSize(12); font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(255, 80, 80, 220))
        painter.drawText(x_px + 20, height // 2 - 10, "ABSORCIÓN  (ωr ≈ ωl)")
        font2 = QFont(); font2.setPointSize(9)
        painter.setFont(font2)
        painter.setPen(QColor(255, 140, 140, 180))
        painter.drawText(x_px + 20, height // 2 + 12,
                         "La onda no se propaga más allá del material")

    # ----------------------------------------------------------
    # phase_kick
    # ----------------------------------------------------------

    def _paint_phase_kick(self, painter, width, centro_y, t, res):
        atomos_px = self._posiciones_atomos_px(width)
        N         = len(atomos_px)
        bordes    = [0] + atomos_px + [width]
        n_seg     = 1 if res else N + 1

        delta_phi = phi_emision(self.atomo)
        for i in range(n_seg):
            painter.setPen(QPen(QColor("#ffdd00"), 2))
            for px in range(bordes[i], min(bordes[i + 1], width - 1)):
                x1 = px       * self.dx
                x2 = (px + 1) * self.dx
                y1 = centro_y + _onda_phase_kick(x1, t, i * delta_phi)
                y2 = centro_y + _onda_phase_kick(x2, t, i * delta_phi)
                painter.drawLine(px, int(y1), px + 1, int(y2))

        painter.setPen(QPen(QColor(100, 180, 255, 160), 1))
        for px in atomos_px:
            painter.drawLine(px, 0, px, self.height())

        radio = 8 if N > 5 else 14
        for px in atomos_px:
            _dibujar_atomo_animado(painter, px, centro_y, t, self.atomo, "", radio)

        if res:
            self._paint_absorcion(painter, atomos_px[0], width, self.height())

    # ----------------------------------------------------------
    # incidente_resultante
    # ----------------------------------------------------------

    def _paint_multicapa(self, painter, width, centro_y, t, res):
        atomos_px = self._posiciones_atomos_px(width)
        N         = len(atomos_px)
        # Usar el color dinámico de la longitud de onda como base
        C_inc = np.array(self.wave_color_rgb)
        # Color resultante: versión más clara/brillante del color incidente
        C_res = np.array([
            min(255, int(self.wave_color_rgb[0] * 1.3)),
            min(255, int(self.wave_color_rgb[1] * 1.3)),
            min(255, int(self.wave_color_rgb[2] * 1.3))
        ])

        # ── Propagación física capa a capa ────────────────────────
        #
        # Implementación directa de las ecuaciones de la imagen:
        #
        #   φ           = phi_emision(ωr, ωl)          — fijo para todo el material
        #   E0_capa     = amplitud de la incidente que llega a la capa i
        #   A_x         = q·E0_capa / (m·(ωr²−ωl²))   — amplitud del electrón
        #   f_i(x,t)    = E0_capa · sin(kx − ωt + fase_inc)  — incidente de la capa
        #   g_i(x,t)    = A_x_vis · sin(kx − ωt + φ)         — emitida (φ absoluto)
        #   r_i(x,t)    = f_i + g_i                           — resultante = nueva inc
        #
        # En fasores:  r_i = E0_capa·e^(i·fase_inc) + A_x_vis·e^(iφ)
        # Nota: φ NO se acumula — es siempre el ángulo de Lorentz puro.
        #
        # segmentos[0] = incidente pura = 50+0j (amp=50, fase=0)
        # segmentos[i] = resultante tras la capa i
        phi = phi_emision(self.atomo)
        inc = complex(50.0, 0)    # incidente inicial: A1=50, fase=0
        segmentos = [inc]
        for _ in range(N):
            # 1. Campo eléctrico de la incidente que llega a este átomo
            E0_capa = abs(inc)
            fase_inc = cmath.phase(inc)

            # 2. A_x = q·E0_capa / (m·(ωr²−ωl²))
            denom = self.atomo.m * (self.atomo.omega_r**2 - _waves.OMEGA_L**2)
            if abs(denom) < 1e-60:
                denom = 1e-60
            A_x_fis = (self.atomo.q * E0_capa) / denom
            A_x_vis = _escalar_amplitud_con_atomo(A_x_fis, self.atomo)

            # 3. f_i = inc  (fasor de la incidente, ya lo tenemos)
            # 4. g_i = A_x_vis · e^(iφ)  — φ absoluto, no relativo a fase_inc
            emit = A_x_vis * cmath.exp(1j * phi)

            # 5. r_i = f_i + g_i
            res_i = inc + emit
            if abs(res_i) > 500:
                res_i = 500 * res_i / abs(res_i)
            segmentos.append(res_i)

            # La resultante es la nueva incidente
            inc = res_i

        # ── Segmento 0: onda incidente pura ──────────────────────
        painter.setPen(QPen(self.wave_color, 2))
        for px in range(atomos_px[0]):
            x1 = px * self.dx; x2 = (px + 1) * self.dx
            y1 = centro_y + onda_incidente(x1, t)
            y2 = centro_y + onda_incidente(x2, t)
            painter.drawLine(px, int(y1), px + 1, int(y2))

        # ── Segmentos 1..N: resultante acumulada por capa ────────
        if not res:
            for i in range(N):
                px_start = atomos_px[i]
                px_end   = atomos_px[i + 1] if i + 1 < N else width
                amp      = abs(segmentos[i + 1])
                fase_seg = cmath.phase(segmentos[i + 1])
                alpha    = i / max(N - 1, 1)
                rgb      = ((1 - alpha) * C_inc + alpha * C_res).astype(int)
                painter.setPen(QPen(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2])), 2))
                for px in range(px_start, min(px_end, width - 1)):
                    x1 = px * self.dx; x2 = (px + 1) * self.dx
                    y1 = centro_y + amp * np.sin(_waves.K_1 * x1 - _waves.OMEGA_L * t + fase_seg)
                    y2 = centro_y + amp * np.sin(_waves.K_1 * x2 - _waves.OMEGA_L * t + fase_seg)
                    painter.drawLine(px, int(y1), px + 1, int(y2))

        radio = 10 if N > 5 else 16
        for px in atomos_px:
            _dibujar_atomo_animado(painter, px, centro_y, t, self.atomo,
                                   "" if N > 1 else self.atomo.nombre, radio)

        painter.setPen(QPen(QColor(70, 70, 70, 90), 1))
        for px in atomos_px:
            painter.drawLine(px, 0, px, self.height())

        if res:
            self._paint_absorcion(painter, atomos_px[0], width, self.height())

    # ----------------------------------------------------------
    # Modos simples
    # ----------------------------------------------------------

    def _paint_modo_unico(self, painter, width, centro_y, t, res):
        atomo_cx = width // 2

        if self.wave_mode == "emitida":
            color   = QColor("#ffcc66")
            wave_fn = lambda x, t_: onda_emitida(abs(x), t_, self.atomo)
        elif self.wave_mode == "resultante":
            # La resultante tiene el mismo color que la incidente (misma frecuencia)
            color   = self.wave_color
            wave_fn = lambda x, t_: onda_resultante(x, t_, self.atomo)
        else:
            # onda incidente: usa el color dinámico
            color   = self.wave_color
            wave_fn = lambda x, t_: onda_incidente(x, t_)

        painter.setPen(QPen(color, 3))

        if res and self.wave_mode in ("resultante", "emitida"):
            _dibujar_atomo_animado(painter, atomo_cx, centro_y,
                                   t, self.atomo, self.atomo.nombre)
            self._paint_absorcion(painter, atomo_cx, width, self.height())
            return

        start_x = atomo_cx + 1 if self.wave_mode == "resultante" else 0
        end_x   = width        if self.wave_mode == "resultante" else width - 1
        if res and self.wave_mode == "incidente":
            end_x = atomo_cx

        for px in range(start_x, end_x):
            if self.wave_mode == "emitida":
                x1 = (px - atomo_cx) * self.dx
                x2 = (px + 1 - atomo_cx) * self.dx
            else:
                x1 = px * self.dx; x2 = (px + 1) * self.dx
            y1 = centro_y + wave_fn(x1, t)
            y2 = centro_y + wave_fn(x2, t)
            painter.drawLine(px, int(y1), px + 1, int(y2))

        _dibujar_atomo_animado(painter, atomo_cx, centro_y,
                               t, self.atomo, self.atomo.nombre)
        if res:
            self._paint_absorcion(painter, atomo_cx, width, self.height())

    # ----------------------------------------------------------
    # Leyenda
    # ----------------------------------------------------------

    def _paint_leyenda(self, painter, res):
        font = QFont(); font.setPointSize(9)
        painter.setFont(font)

        if res:
            painter.setPen(QColor("#00ff88"))
            painter.drawText(20, 20, "── Onda incidente")
            painter.setPen(QColor(255, 80, 80))
            painter.drawText(20, 38, "✕  Onda absorbida  (ωr = ωl)")
            return

        if self.wave_mode == "phase_kick":
            painter.setPen(QColor("#ffdd00"))
            painter.drawText(20, 20, "── Phase kick  (estilo 3B1B)")
            painter.setPen(QColor("#ff6666"))
            painter.drawText(20, 38, f"φ = {phi_emision(self.atomo):.3f} rad  (calculado de K)")
            painter.setPen(QColor("#aaaaaa"))
            painter.drawText(20, 56, f"N = {self.n_atomos} átomos")
        elif self.wave_mode == "incidente_resultante":
            painter.setPen(QColor("#00ff88"))
            painter.drawText(20, 20, "── Onda incidente")
            painter.setPen(QColor("#cfe966"))
            painter.drawText(20, 38, "── Onda resultante  (por segmento)")
            painter.setPen(QColor("#aaaaaa"))
            A_vis = _escalar_amplitud(amplitud_oscilacion(self.atomo))
            painter.drawText(20, 56, f"N = {self.n_atomos}  |  A_x = {A_vis:.1f} px")
        elif self.wave_mode == "emitida":
            painter.setPen(QColor("#ffcc66"))
            painter.drawText(20, 20, "── Onda emitida")
        elif self.wave_mode == "resultante":
            painter.setPen(QColor("#cfe966"))
            painter.drawText(20, 20, "── Onda resultante")
        else:
            painter.setPen(QColor("#00ff88"))
            painter.drawText(20, 20, "── Onda incidente")

        if self.wave_mode not in ("incidente_resultante", "phase_kick"):
            painter.setPen(QColor("#aaaaaa"))
            A_vis = _escalar_amplitud(amplitud_oscilacion(self.atomo))
            painter.drawText(20, 56,
                f"Átomo: {self.atomo.nombre}  |  A_x = {A_vis:.1f} px")