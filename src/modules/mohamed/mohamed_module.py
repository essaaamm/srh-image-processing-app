"""Mohamed's four shape-safe, Napari-compatible visible image effects."""

from pathlib import Path
import imageio.v3 as iio
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget
from scipy.ndimage import gaussian_filter, sobel
from modules.i_image_module import IImageModule

EFFECTS = ("Black & White Drama", "Neon Edge Vision", "Pop Art Poster", "Pencil Sketch")


class MohamedControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.setStyleSheet("QWidget{background:#20242b;color:#e8edf2} QComboBox,QSlider,QPushButton{padding:6px} QPushButton{background:#2c8cff;border:0;border-radius:4px}")
        layout = QVBoxLayout(self)
        title = QLabel("<h2>Mohamed Visible Effects Module</h2>"); layout.addWidget(title)
        form = QFormLayout(); layout.addLayout(form)
        self.effect_selector = QComboBox(); self.effect_selector.addItems(EFFECTS); form.addRow("Effect", self.effect_selector)
        self.strength_slider = QSlider(Qt.Horizontal); self.strength_slider.setRange(0, 100); self.strength_slider.setValue(100); form.addRow("Strength", self.strength_slider)
        self.status = QLabel("Ready — select an effect"); layout.addWidget(self.status)
        self.apply_button = QPushButton("Apply Processing"); self.reset_button = QPushButton("Reset")
        self.auto_apply = QCheckBox("Auto-apply (off by default)"); self.auto_apply.setChecked(False)
        layout.addWidget(self.apply_button); layout.addWidget(self.reset_button); layout.addWidget(self.auto_apply); layout.addStretch()
        self.apply_button.clicked.connect(self._apply); self.reset_button.clicked.connect(self._reset)
        self.effect_selector.currentTextChanged.connect(self._selection_changed); self.strength_slider.valueChanged.connect(self._selection_changed)

    def _selection_changed(self, *_):
        self.status.setText(f"Selected: {self.effect_selector.currentText()}")
        if self.auto_apply.isChecked(): self._apply()

    def _apply(self):
        effect = self.effect_selector.currentText(); self.status.setText(f"Running: {effect}")
        self.process_requested.emit({"operation": effect, "strength": self.strength_slider.value() / 100.0})

    def _reset(self):
        self.status.setText("Reset requested")
        self.process_requested.emit({"operation": "__reset__", "strength": 1.0})


class MohamedImageModule(IImageModule):
    def __init__(self): self._controls_widget = None
    def get_name(self) -> str: return "Mohamed Visible Effects Module"
    def get_supported_formats(self) -> list[str]: return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]
    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = MohamedControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_request)
        return self._controls_widget
    def _handle_request(self, params):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)
    def load_image(self, file_path: str):
        try:
            image = np.asarray(iio.imread(file_path))
            _validate(image)
            detected = "RGBA" if image.ndim == 3 and image.shape[-1] == 4 else "RGB" if image.ndim == 3 and image.shape[-1] == 3 else "grayscale"
            print(f"Loaded image: shape={image.shape} dtype={image.dtype} min={image.min()} max={image.max()} {detected}=True")
            return True, image, {"name": Path(file_path).name, "original_shape": image.shape,
                "rgb": bool(image.ndim == 3 and image.shape[-1] in (3, 4))}, None
        except Exception as exc:
            print(f"Error loading image {file_path}: {exc}"); return False, None, {}, None
    def process_image(self, image_data, metadata, params=None):
        image = np.asarray(image_data); _validate(image)
        operation = (params or {}).get("operation", EFFECTS[0]); strength = float((params or {}).get("strength", 1.0))
        if operation == "__reset__": return image.copy()
        if operation not in EFFECTS: raise ValueError(f"Unknown Mohamed effect: {operation}")
        unit, restore = _unit(image); effected = _apply(unit, operation); result = unit * (1-strength) + effected * strength
        output = np.ascontiguousarray(restore(np.clip(result, 0, 1))); _validate(output)
        if output.shape != image.shape: raise RuntimeError(f"effect changed shape {image.shape} -> {output.shape}")
        print(f"Processing effect: {operation}\nInput shape: {image.shape}\nOutput shape: {output.shape}\nInput dtype: {image.dtype}\nOutput dtype: {output.dtype}\nOutput minimum: {output.min()}\nOutput maximum: {output.max()}")
        return output


ImageModule = MohamedImageModule

def _validate(a):
    if not isinstance(a, np.ndarray) or a.ndim < 2 or a.size == 0 or any(s == 0 for s in a.shape): raise ValueError(f"invalid image shape {getattr(a,'shape',None)}")
    if not np.issubdtype(a.dtype, np.number) and a.dtype != np.bool_: raise TypeError(f"unsupported image dtype {a.dtype}")

def _unit(a):
    if a.dtype == np.bool_: return a.astype(np.float32), lambda x: x >= .5
    if np.issubdtype(a.dtype, np.integer):
        info=np.iinfo(a.dtype); span=float(info.max-info.min); return (a.astype(np.float32)-info.min)/span, lambda x: np.rint(x*span+info.min).clip(info.min,info.max).astype(a.dtype)
    finite=a[np.isfinite(a)]; lo=float(finite.min()) if finite.size else 0.; hi=float(finite.max()) if finite.size else 1.; span=hi-lo
    return (np.nan_to_num((a.astype(np.float32)-lo)/span) if span else np.zeros_like(a,dtype=np.float32)), lambda x: (x*span+lo).astype(a.dtype)

def _gray(a): return a[...,0]*.2126+a[...,1]*.7152+a[...,2]*.0722
def _edges(g):
    e=np.hypot(sobel(g,axis=-1,mode='reflect'),sobel(g,axis=-2,mode='reflect')); m=float(e.max()); return e/m if m else e
def _apply(a, op):
    if a.ndim == 3 and a.shape[-1] in (3,4):
        rgb=a[...,:3]; g=_gray(rgb)
        if op=='Black & White Drama': out=np.repeat(np.clip((g-.5)*1.9+.5,0,1)[...,None],3,-1)
        elif op=='Neon Edge Vision':
            e=_edges(gaussian_filter(g,.8))**.5; out=np.stack((e,.12*e,np.clip(1.4*e,0,1)),-1)
        elif op=='Pop Art Poster':
            q=np.floor(np.clip(rgb,0,.999)*5)/4; out=np.stack((q[...,1],q[...,2],q[...,0]),-1)
        else: out=np.repeat(_pencil(g)[...,None],3,-1)
        return np.concatenate((out,a[...,3:4]),-1) if a.shape[-1]==4 else out
    if a.ndim == 2: return _apply_gray(a,op)
    return np.stack([_apply_gray(x,op) for x in a.reshape((-1,)+a.shape[-2:])]).reshape(a.shape)
def _apply_gray(g,op):
    if op=='Black & White Drama': return np.clip((g-.5)*1.9+.5,0,1)
    if op=='Neon Edge Vision': return _edges(gaussian_filter(g,.8))**.5
    if op=='Pop Art Poster': return np.floor(np.clip(g,0,.999)*5)/4
    return _pencil(g)
def _pencil(g):
    inv=1-g; blur=gaussian_filter(inv,4); return np.clip((g/np.maximum(1-blur,.04))*(1-.7*_edges(g)),0,1)
