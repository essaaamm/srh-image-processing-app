from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox,
    QStackedWidget, QDoubleSpinBox, QSpinBox, QCheckBox, QGridLayout
)
from PySide6.QtCore import Signal
import numpy as np
import imageio  # For general image loading (can use Pillow too)

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore


# --- Frequency-domain helpers -------------------------------------------------
# Implements the padded / centered DFT filtering pipeline from lab4:
#   1. Zero-pad the MxN image to P=2M, Q=2N to avoid circular wraparound
#   2. Take the FFT and shift the zero-frequency component to the centre
#   3. Multiply by a transfer function H(u, v) built from the distance to the centre
#   4. Inverse-shift, inverse-FFT and crop back to the original MxN region

def _distance_grid(p: int, q: int) -> np.ndarray:
    """Distance of every (u, v) frequency-domain coordinate from the centre of a PxQ grid."""
    u = np.arange(p) - p // 2
    v = np.arange(q) - q // 2
    vv, uu = np.meshgrid(v, u)
    return np.sqrt(uu ** 2 + vv ** 2)


def _fft_centered(channel: np.ndarray):
    m, n = channel.shape
    p, q = 2 * m, 2 * n
    padded = np.zeros((p, q), dtype=float)
    padded[:m, :n] = channel
    spectrum = np.fft.fftshift(np.fft.fft2(padded))
    return spectrum, p, q


def _ifft_cropped(spectrum: np.ndarray, transfer_fn: np.ndarray, m: int, n: int) -> np.ndarray:
    filtered = spectrum * transfer_fn
    restored = np.fft.ifft2(np.fft.ifftshift(filtered))
    return np.real(restored)[:m, :n]


def gaussian_lowpass(d: np.ndarray, d0: float) -> np.ndarray:
    return np.exp(-(d ** 2) / (2 * (d0 ** 2)))


def butterworth_highpass(d: np.ndarray, d0: float, order: int) -> np.ndarray:
    # H(0, 0) is defined as 0 for the highpass case (d0 / 0 would blow up otherwise)
    with np.errstate(divide='ignore'):
        h = 1.0 / (1.0 + (d0 / np.where(d == 0, np.finfo(float).eps, d)) ** (2 * order))
    h[d == 0] = 0.0
    return h


def equalize_hist(normalized: np.ndarray, num_bins: int = 256) -> np.ndarray:
    """Histogram equalization implemented with plain Numpy: build the
    histogram of a [0, 1]-normalized image, turn it into a cumulative
    distribution function, normalize that CDF to [0, 1], and use it as the
    intensity transfer function (per Gonzalez & Woods)."""
    flat = normalized.ravel()
    histogram, _ = np.histogram(flat, bins=num_bins, range=(0.0, 1.0))
    cdf = histogram.cumsum().astype(float)
    cdf /= cdf[-1] if cdf[-1] > 0 else 1.0
    bin_indices = np.clip((flat * (num_bins - 1)).astype(int), 0, num_bins - 1)
    return cdf[bin_indices].reshape(normalized.shape)


def _apply_channelwise(image_data: np.ndarray, transfer_fn_builder) -> np.ndarray:
    """Runs the FFT filter pipeline on a grayscale or RGB(A) image, channel by channel."""
    is_color = image_data.ndim == 3 and image_data.shape[2] in (3, 4)
    channels = range(image_data.shape[2]) if is_color else [None]

    def process_one(channel_data: np.ndarray) -> np.ndarray:
        spectrum, p, q = _fft_centered(channel_data.astype(float))
        d = _distance_grid(p, q)
        h = transfer_fn_builder(d)
        return _ifft_cropped(spectrum, h, *channel_data.shape)

    if is_color:
        out_channels = []
        for c in channels:
            if is_color and image_data.shape[2] == 4 and c == 3:
                out_channels.append(image_data[:, :, c].astype(float))  # keep alpha untouched
            else:
                out_channels.append(process_one(image_data[:, :, c]))
        return np.stack(out_channels, axis=-1)
    return process_one(image_data)


# --- Parameter Widgets for Different Operations --------------------------------
class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError


def _make_cutoff_spinbox(default=50.0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setMinimum(1.0)
    box.setMaximum(500.0)
    box.setValue(default)
    box.setSingleStep(1.0)
    return box


def _make_order_spinbox(default=2) -> QSpinBox:
    box = QSpinBox()
    box.setMinimum(1)
    box.setMaximum(10)
    box.setValue(default)
    return box


class CutoffOnlyParamsWidget(BaseParamsWidget):
    """Widget for the Gaussian Low-Pass filter, which only needs a cutoff radius D0."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Cutoff Radius D0 (pixels, in padded frequency domain):"))
        self.d0_spinbox = _make_cutoff_spinbox()
        layout.addWidget(self.d0_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'d0': self.d0_spinbox.value()}


class ButterworthParamsWidget(BaseParamsWidget):
    """Widget for Butterworth low/high-pass filters: cutoff radius D0 plus filter order n."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Cutoff Radius D0 (pixels, in padded frequency domain):"))
        self.d0_spinbox = _make_cutoff_spinbox()
        layout.addWidget(self.d0_spinbox)
        layout.addWidget(QLabel("Filter Order n:"))
        self.order_spinbox = _make_order_spinbox()
        layout.addWidget(self.order_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'d0': self.d0_spinbox.value(), 'order': self.order_spinbox.value()}


class HighFrequencyEmphasisParamsWidget(BaseParamsWidget):
    """Widget for High-Frequency Emphasis Filtering: a Butterworth high-pass filter
    combined with an offset (a) and a boost multiplier (b): H_hfe = a + b * H_hp
    Optionally followed by histogram equalization, the classic textbook combo.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Cutoff Radius D0 (pixels, in padded frequency domain):"))
        self.d0_spinbox = _make_cutoff_spinbox(default=30.0)
        layout.addWidget(self.d0_spinbox)

        layout.addWidget(QLabel("Filter Order n:"))
        self.order_spinbox = _make_order_spinbox()
        layout.addWidget(self.order_spinbox)

        layout.addWidget(QLabel("Offset a (low-frequency preservation):"))
        self.a_spinbox = QDoubleSpinBox()
        self.a_spinbox.setMinimum(0.0)
        self.a_spinbox.setMaximum(2.0)
        self.a_spinbox.setSingleStep(0.05)
        self.a_spinbox.setValue(0.5)
        layout.addWidget(self.a_spinbox)

        layout.addWidget(QLabel("Boost b (high-frequency emphasis):"))
        self.b_spinbox = QDoubleSpinBox()
        self.b_spinbox.setMinimum(0.0)
        self.b_spinbox.setMaximum(5.0)
        self.b_spinbox.setSingleStep(0.1)
        self.b_spinbox.setValue(2.0)
        layout.addWidget(self.b_spinbox)

        self.equalize_checkbox = QCheckBox("Apply histogram equalization afterwards")
        layout.addWidget(self.equalize_checkbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'd0': self.d0_spinbox.value(),
            'order': self.order_spinbox.value(),
            'a': self.a_spinbox.value(),
            'b': self.b_spinbox.value(),
            'equalize': self.equalize_checkbox.isChecked(),
        }


# --- Control widget --------------------------------------------------------------
class amjadControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>amjad - Frequency Domain Studio</h3>"))
        layout.addWidget(QLabel(
            "Filters implemented directly in the Fourier domain: pad, centre, "
            "build a transfer function H(u,v), multiply, then invert and crop."
        ))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        operations = {
            "Gaussian Low-Pass Filter": CutoffOnlyParamsWidget,
            "Butterworth High-Pass Filter": ButterworthParamsWidget,
            "High-Frequency Emphasis Filter": HighFrequencyEmphasisParamsWidget,
        }

        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])


# --- Module ------------------------------------------------------------------------
class amjadImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "amjad Frequency Domain Studio"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = amjadControlsWidget(module_manager, parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            if image_data.ndim not in (2, 3):
                print(f"Warning: Unexpected image dimensions {image_data.shape}")
            metadata = {'name': file_path.split('/')[-1]}
            return True, image_data, metadata, None
        except Exception as e:
            print(f"Error loading image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()
        operation = params.get('operation')
        original_dtype = image_data.dtype
        original_max = 255.0 if np.issubdtype(original_dtype, np.integer) else float(np.max(image_data) or 1.0)

        if operation == "Gaussian Low-Pass Filter":
            d0 = params.get('d0', 50.0)
            processed_data = _apply_channelwise(processed_data, lambda d: gaussian_lowpass(d, d0))

        elif operation == "Butterworth High-Pass Filter":
            d0 = params.get('d0', 50.0)
            order = params.get('order', 2)
            processed_data = _apply_channelwise(processed_data, lambda d: butterworth_highpass(d, d0, order))

        elif operation == "High-Frequency Emphasis Filter":
            d0 = params.get('d0', 30.0)
            order = params.get('order', 2)
            a = params.get('a', 0.5)
            b = params.get('b', 2.0)
            equalize = params.get('equalize', False)

            def hfe_transfer(d):
                return a + b * butterworth_highpass(d, d0, order)

            processed_data = _apply_channelwise(processed_data, hfe_transfer)
            processed_data = np.clip(processed_data, 0, original_max)
            if equalize:
                normalized = processed_data / (original_max if original_max else 1.0)
                normalized = equalize_hist(normalized)
                processed_data = normalized * original_max

        # Clip and cast back to the original data type
        processed_data = np.clip(processed_data, 0, original_max)
        processed_data = processed_data.astype(original_dtype)

        return processed_data