"""
Simulador de Interacción Radiación-Materia
Modelo de Lorentz (Oscilador Armónico Forzado)
"""

import sys
import numpy as np

from PyQt6.QtWidgets import ( 
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QSpinBox, QFrame,
)
from PyQt6.QtCore import Qt

from ui.wave_canvas import WaveCanvas
from ui.field_canvas import FieldCanvas
from models.reloj import RelojGlobal
from physics.atomo import Atomo
from physics.waves import (
    campo_electrico_incidente, campo_electrico_emitido, campo_electrico_resultante,
    campo_magnetico_incidente, campo_magnetico_emitido, campo_magnetico_resultante,
    OMEGA_L, set_lambda as waves_set_lambda,
)
from physics.waves_no_scale import set_lambda as waves_no_scale_set_lambda
from models.sidebar import CalculationSidebar
from models.panel import Panel


# ── k de resonancia ──────────────────────────────────────────────
# k_res = m · ωl²  →  ωr = ωl cuando k = k_res
M_ELECTRON = 9.1e-31
K_RESONANCIA = M_ELECTRON * OMEGA_L**2   # ≈ 0.1293 N/m


# ── Adaptadores campo magnético ───────────────────────────────────
def B_incidente_visual(x, t):
    return campo_magnetico_incidente(x, t) * 3e8

def B_resultante_visual(x, t, atomo):
    return campo_magnetico_resultante(x, t, atomo) * 3e8

def B_emitida_visual(x, t, atomo):
    return campo_magnetico_emitido(x, t, atomo) * 3e8


# ── Estilo compartido para sliders ────────────────────────────────
def _slider_style(color_handle, color_sub):
    return f"""
        QSlider::groove:horizontal {{
            background: #333; height: 6px; border-radius: 3px;
        }}
        QSlider::handle:horizontal {{
            background: {color_handle};
            border: 1px solid {color_sub};
            width: 14px; height: 14px; margin: -4px 0; border-radius: 7px;
        }}
        QSlider::sub-page:horizontal {{
            background: {color_sub}88; border-radius: 3px;
        }}
    """


# ================================================================
# VENTANA PRINCIPAL
# ================================================================

class Simulador(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Simulador Radiación–Materia  |  Modelo de Lorentz  |  N capas")
        self.resize(1400, 800)
        self.setStyleSheet("QWidget { background-color: #121212; }")

        main_layout = QHBoxLayout(self)

        # ── Átomo ────────────────────────────────────────────
        # Arrancamos con k = 10% de k_resonancia para que la
        # amplitud emitida sea visible desde el inicio.
        k_inicial = 0.10 * K_RESONANCIA
        hidrogeno = Atomo(
            nombre="Hidrógeno",
            masa=M_ELECTRON,
            carga=1.6e-19,
            constante_elastica=k_inicial,
        )

        # ── PANEL IZQUIERDO ──────────────────────────────────
        left_layout = QVBoxLayout()
        # ── Reloj global compartido ───────────────────────────
        self.reloj = RelojGlobal(dt=1e-18, time_scale=200.0, fps=16)

        simulacion = WaveCanvas(hidrogeno, reloj=self.reloj, n_atomos=1)
        self.simulaciones = [simulacion]
        self.is_paused = False

        controles = Panel()
        cl = QVBoxLayout(controles)
        cl.setContentsMargins(12, 12, 12, 12)
        cl.setSpacing(8)

        self.estado_simulacion = QLabel("Simulación: Activa")
        self.estado_simulacion.setStyleSheet("color: #e0e0e0;")
        self.toggle_btn = QPushButton("Pausar")
        self.toggle_sidebar_btn = QPushButton("Ocultar cálculos")
        self.toggle_btn.clicked.connect(self.toggle_simulacion)
        self.toggle_sidebar_btn.clicked.connect(self.toggle_sidebar)

        # ── Slider N átomos ───────────────────────────────────
        n_row = QHBoxLayout()
        n_label = QLabel("Número de capas (N):")
        n_label.setStyleSheet("color: #cfcfcf; font-size: 11px;")
        self.n_value_label = QLabel("1")
        self.n_value_label.setStyleSheet("color: #ffd166; font-size: 12px; font-weight: bold;")
        n_row.addWidget(n_label); n_row.addStretch(); n_row.addWidget(self.n_value_label)

        self.n_slider = QSlider(Qt.Orientation.Horizontal)
        self.n_slider.setMinimum(1); self.n_slider.setMaximum(256)
        self.n_slider.setValue(1)
        self.n_slider.setTickInterval(25)
        self.n_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.n_slider.setStyleSheet(_slider_style("#ffd166", "#cc9900"))
        self.n_slider.valueChanged.connect(self._on_n_changed)

        preset_row = QHBoxLayout(); preset_row.setSpacing(4)
        for val in [1, 10, 50, 100, 256]:
            btn = QPushButton(str(val)); btn.setFixedWidth(38)
            btn.setStyleSheet("""
                QPushButton { background:#2a2a2a; color:#aaaaaa; border:1px solid #555;
                              border-radius:4px; padding:2px; font-size:10px; }
                QPushButton:hover { background:#3a3a3a; color:#ffd166; border-color:#ffd166; }
            """)
            btn.clicked.connect(lambda checked, v=val: self._set_n(v))
            preset_row.addWidget(btn)
        preset_row.addStretch()

        # ── Slider K (constante elástica) — escala logarítmica ─
        # Interno: 0..1000  →  pct_real = 10^(val/250) × 0.1  →  0.1%..10000%
        # Tick especial en 100 % (resonancia)
        k_row = QHBoxLayout()
        k_label = QLabel("Constante K  (% de k_res):")
        k_label.setStyleSheet("color: #cfcfcf; font-size: 11px;")
        self.k_value_label = QLabel("10 %  (sub-res)")
        self.k_value_label.setStyleSheet("color: #66ff66; font-size: 11px; font-weight: bold;")
        k_row.addWidget(k_label); k_row.addStretch(); k_row.addWidget(self.k_value_label)

        self.k_slider = QSlider(Qt.Orientation.Horizontal)
        self.k_slider.setMinimum(500)
        self.k_slider.setMaximum(1500)
        self.k_slider.setValue(500)   # 500 → 10% de k_res (sub-resonante visible)
        self.k_slider.setTickInterval(250)
        self.k_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.k_slider.setStyleSheet(_slider_style("#66ff66", "#33cc33"))
        self.k_slider.valueChanged.connect(self._on_k_changed)

        # Presets logarítmicos: 1% / 10% / ~res / 1000% / 5000%
        k_preset_row = QHBoxLayout(); k_preset_row.setSpacing(4)
        for pct, label in [(1, "1%"), (10, "10%"), (99.5, "~res"), (1000, "1000%"), (5000, "5000%")]:
            btn = QPushButton(label); btn.setFixedWidth(46)
            btn.setStyleSheet("""
                QPushButton { background:#2a2a2a; color:#aaaaaa; border:1px solid #555;
                              border-radius:4px; padding:2px; font-size:10px; }
                QPushButton:hover { background:#3a3a3a; color:#66ff66; border-color:#66ff66; }
            """)
            val = int(250 * np.log10(max(pct, 0.1) / 0.1))
            val = max(0, min(1000, val))
            btn.clicked.connect(lambda checked, v=val: self.k_slider.setValue(v))
            k_preset_row.addWidget(btn)
        k_preset_row.addStretch()

        # ── Slider λ (longitud de onda) ────────────────────────
        # Rango 200 nm (UV) → 1000 nm (IR), paso 1 nm
        lam_row = QHBoxLayout()
        lam_label = QLabel("Longitud de onda  λ:")
        lam_label.setStyleSheet("color: #cfcfcf; font-size: 11px;")
        self.lam_value_label = QLabel("500 nm  🟢")
        self.lam_value_label.setStyleSheet("color: #aaffaa; font-size: 11px; font-weight: bold;")
        lam_row.addWidget(lam_label); lam_row.addStretch(); lam_row.addWidget(self.lam_value_label)

        self.lam_slider = QSlider(Qt.Orientation.Horizontal)
        self.lam_slider.setMinimum(200)
        self.lam_slider.setMaximum(1000)
        self.lam_slider.setValue(500)
        self.lam_slider.setTickInterval(100)
        self.lam_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.lam_slider.setStyleSheet(_slider_style("#aaffaa", "#44cc44"))
        self.lam_slider.valueChanged.connect(self._on_lambda_changed)

        # Presets λ: UV / violeta / azul / verde / rojo / IR
        lam_preset_row = QHBoxLayout(); lam_preset_row.setSpacing(4)
        for nm, label, col in [
            (250, "UV",  "#ccccff"),
            (400, "400", "#cc88ff"),
            (450, "450", "#8888ff"),
            (500, "500", "#88ff88"),
            (650, "650", "#ff6666"),
            (850, "IR",  "#ffaa66"),
        ]:
            btn = QPushButton(label); btn.setFixedWidth(36)
            btn.setStyleSheet(f"""
                QPushButton {{ background:#2a2a2a; color:{col}; border:1px solid #555;
                              border-radius:4px; padding:2px; font-size:10px; }}
                QPushButton:hover {{ background:#3a3a3a; border-color:{col}; }}
            """)
            btn.clicked.connect(lambda checked, v=nm: self.lam_slider.setValue(v))
            lam_preset_row.addWidget(btn)
        lam_preset_row.addStretch()

        # ── Phase kick (visible solo en modo phase_kick) ───────
        self.pk_container = QWidget()
        pk_cl = QVBoxLayout(self.pk_container)
        pk_cl.setContentsMargins(0, 0, 0, 0); pk_cl.setSpacing(6)

        pk_row = QHBoxLayout()
        pk_label = QLabel("Phase kick por capa:")
        pk_label.setStyleSheet("color: #cfcfcf; font-size: 11px;")
        self.pk_value_label = QLabel("0.00 rad")
        self.pk_value_label.setStyleSheet("color: #ff6666; font-size: 12px; font-weight: bold;")
        pk_row.addWidget(pk_label); pk_row.addStretch(); pk_row.addWidget(self.pk_value_label)

        self.pk_slider = QSlider(Qt.Orientation.Horizontal)
        self.pk_slider.setMinimum(0); self.pk_slider.setMaximum(70)
        self.pk_slider.setValue(0)
        self.pk_slider.setTickInterval(31)
        self.pk_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.pk_slider.setStyleSheet(_slider_style("#ff6666", "#cc2222"))
        self.pk_slider.valueChanged.connect(self._on_pk_changed)

        pk_cl.addLayout(pk_row)
        pk_cl.addWidget(self.pk_slider)
        self.pk_container.setVisible(False)

        # ── Ensamblar controles ───────────────────────────────
        cl.addWidget(self.estado_simulacion)
        cl.addWidget(self.toggle_btn)
        cl.addWidget(self.toggle_sidebar_btn)
        cl.addLayout(n_row)
        cl.addWidget(self.n_slider)
        cl.addLayout(preset_row)
        cl.addLayout(k_row)
        cl.addWidget(self.k_slider)
        cl.addLayout(k_preset_row)
        cl.addLayout(lam_row)
        cl.addWidget(self.lam_slider)
        cl.addLayout(lam_preset_row)
        cl.addWidget(self.pk_container)
        cl.addStretch(1)

        left_layout.addWidget(simulacion, 7)
        left_layout.addWidget(controles, 3)

        # ── PANEL DERECHO ─────────────────────────────────────
        right_layout = QVBoxLayout()

        campo_electrico = FieldCanvas(
            atomo=hidrogeno,
            reloj=self.reloj,
            incidente_func=campo_electrico_incidente,
            resultante_func=campo_electrico_resultante,
            emitida_func=campo_electrico_emitido,
            color="#00bfff",
            titulo="Campo Eléctrico  E(x,t)",
        )
        campo_magnetico = FieldCanvas(
            atomo=hidrogeno,
            reloj=self.reloj,
            incidente_func=B_incidente_visual,
            resultante_func=B_resultante_visual,
            emitida_func=B_emitida_visual,
            color="#ff4477",
            titulo="Campo Magnético  B(x,t)",
        )

        self.sidebar = CalculationSidebar(
            simulacion, hidrogeno,
            on_wave_mode_change=self.set_wave_mode,
        )

        self.simulaciones += [campo_electrico, campo_magnetico, self.sidebar]
        self.wave_targets  = [simulacion, campo_electrico, campo_magnetico]
        self.simulacion_principal = simulacion

        right_layout.addWidget(campo_electrico, 3)
        right_layout.addWidget(campo_magnetico, 3)
        right_layout.addWidget(self.sidebar,    4)

        main_layout.addLayout(left_layout,  7)
        main_layout.addLayout(right_layout, 3)

    # ── Handlers ─────────────────────────────────────────────

    def _on_n_changed(self, value):
        self.n_value_label.setText(str(value))
        self.simulacion_principal.set_n_atomos(value)

    def _set_n(self, value):
        self.n_slider.setValue(value)

    def _on_k_changed(self, val):
        """
        val = 0..1000  →  pct = 0.1 × 10^(val/250)  →  0.1%..10000%

        Escala logarítmica para cubrir sub-resonante profundo y super-resonante lejano.
        El tick de resonancia está en val=750 (pct=100%).
        """
        pct = 0.1 * (10 ** (val / 250.0))

        # Evitar exactamente resonancia (denominador → 0)
        if 99.0 < pct < 101.0:
            pct = 99.0 if pct < 100 else 101.0

        # k_res se recalcula siempre con el OMEGA_L actual (puede haber cambiado con λ)
        import physics.waves as _w
        k_res_actual = M_ELECTRON * _w.OMEGA_L**2
        k_valor = (pct / 100.0) * k_res_actual

        if pct < 99.0:
            zona  = "sub-res"
            color = "#66ff66"
        elif pct > 101.0:
            zona  = "super-res"
            color = "#ff9944"
        else:
            zona  = "resonancia"
            color = "#ff4444"

        if pct < 1:
            pct_str = f"{pct:.2f} %"
        elif pct < 100:
            pct_str = f"{pct:.1f} %"
        else:
            pct_str = f"{pct:.0f} %"

        self.k_value_label.setText(f"{pct_str}  ({zona})")
        self.k_value_label.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold;")

        for target in self.wave_targets:
            target.atomo.set_k(k_valor)
            target.update()
        self.sidebar.atomo.set_k(k_valor)
        self.sidebar.update_values()

    def _on_lambda_changed(self, nm):
        """
        nm = 200..1000  →  actualiza OMEGA_L, K_1, GAMMA en waves.py
        y recalcula K_RESONANCIA para que el slider K siga siendo relativo a la resonancia.
        """
        waves_set_lambda(nm)
        waves_no_scale_set_lambda(nm)

        # Etiqueta + color de luz
        if nm < 380:
            zona, color = "UV",       "#ddccff"
        elif nm < 450:
            zona, color = "violeta",  "#cc88ff"
        elif nm < 495:
            zona, color = "azul",     "#88aaff"
        elif nm < 570:
            zona, color = "verde",    "#88ff88"
        elif nm < 590:
            zona, color = "amarillo", "#ffff66"
        elif nm < 625:
            zona, color = "naranja",  "#ffaa44"
        elif nm < 750:
            zona, color = "rojo",     "#ff6655"
        else:
            zona, color = "IR",       "#ffbb88"

        self.lam_value_label.setText(f"{nm} nm  ({zona})")
        self.lam_value_label.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: bold;")

        # Actualizar color de las ondas en todos los canvas
        self.simulacion_principal.set_wavelength_color(nm)
        for target in self.wave_targets:
            if hasattr(target, 'set_wavelength_color'):
                target.set_wavelength_color(nm)

        # Forzar refresco de todo: K sigue siendo % de la nueva k_res
        self._on_k_changed(self.k_slider.value())


    def _on_pk_changed(self, value):
        rad = value / 100.0
        self.pk_value_label.setText(f"{rad:.2f} rad")
        self.simulacion_principal.set_phase_kick(rad)

    def toggle_simulacion(self):
        if self.is_paused:
            self.reloj.start()
            self.sidebar.start()
            self.estado_simulacion.setText("Simulación: Activa")
            self.toggle_btn.setText("Pausar")
            self.is_paused = False
        else:
            self.reloj.pause()
            self.sidebar.pause()
            self.estado_simulacion.setText("Simulación: Pausada")
            self.toggle_btn.setText("Reanudar")
            self.is_paused = True

    def toggle_sidebar(self):
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        self.toggle_sidebar_btn.setText(
            "Mostrar cálculos" if visible else "Ocultar cálculos"
        )

    def set_wave_mode(self, mode):
        for target in self.wave_targets:
            target.set_wave_mode(mode)
        self.pk_container.setVisible(mode == "phase_kick")


# ================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ventana = Simulador()
    ventana.show()
    sys.exit(app.exec())