from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QSpinBox, QGridLayout
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio # For general image loading (can use Pillow too)
import skimage.exposure

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore

# --- Parameter Widgets for Different Operations ---
class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError

class NoParamsWidget(BaseParamsWidget):
    """A placeholder widget for operations with no parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}

class HomomorphicParamsWidget(BaseParamsWidget):
    """A widget for Homomorphic Filter parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Cutoff Frequency (D0):"))
        self.cutoff_spinbox = QDoubleSpinBox()
        self.cutoff_spinbox.setMinimum(1.0)
        self.cutoff_spinbox.setMaximum(500.0)
        self.cutoff_spinbox.setValue(30.0)
        layout.addWidget(self.cutoff_spinbox)

        layout.addWidget(QLabel("Gamma Low:"))
        self.gamma_low_spinbox = QDoubleSpinBox()
        self.gamma_low_spinbox.setMinimum(0.0)
        self.gamma_low_spinbox.setMaximum(2.0)
        self.gamma_low_spinbox.setValue(0.5)
        self.gamma_low_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_low_spinbox)

        layout.addWidget(QLabel("Gamma High:"))
        self.gamma_high_spinbox = QDoubleSpinBox()
        self.gamma_high_spinbox.setMinimum(0.1)
        self.gamma_high_spinbox.setMaximum(5.0)
        self.gamma_high_spinbox.setValue(2.0)
        self.gamma_high_spinbox.setSingleStep(0.1)
        layout.addWidget(self.gamma_high_spinbox)

        layout.addWidget(QLabel("Sharpness (c):"))
        self.c_spinbox = QDoubleSpinBox()
        self.c_spinbox.setMinimum(0.1)
        self.c_spinbox.setMaximum(10.0)
        self.c_spinbox.setValue(1.0)
        self.c_spinbox.setSingleStep(0.1)
        layout.addWidget(self.c_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'cutoff': self.cutoff_spinbox.value(),
            'gamma_low': self.gamma_low_spinbox.value(),
            'gamma_high': self.gamma_high_spinbox.value(),
            'c': self.c_spinbox.value(),
        }

class NDVIParamsWidget(BaseParamsWidget):
    """A widget for selecting the Red and NIR band indices used for NDVI."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Red Band Index:"))
        self.red_band_spinbox = QSpinBox()
        self.red_band_spinbox.setMinimum(0)
        self.red_band_spinbox.setMaximum(10)
        self.red_band_spinbox.setValue(0)
        layout.addWidget(self.red_band_spinbox)

        layout.addWidget(QLabel("NIR Band Index:"))
        self.nir_band_spinbox = QSpinBox()
        self.nir_band_spinbox.setMinimum(0)
        self.nir_band_spinbox.setMaximum(10)
        self.nir_band_spinbox.setValue(1)
        layout.addWidget(self.nir_band_spinbox)

        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'red_band': self.red_band_spinbox.value(),
            'nir_band': self.nir_band_spinbox.value(),
        }

# Define a custom control widget
class adilControlsWidget(QWidget):
    # Signal to request processing from the module manager
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        # Stacked widget to hold the parameter UIs
        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "Histogram Equalization": NoParamsWidget,
            "Homomorphic Filter": HomomorphicParamsWidget,
            "Tasseled Cap Transformation": NoParamsWidget,
            "NDVI": NDVIParamsWidget,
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
        params['operation'] = operation_name # Add operation name to params
        self.process_requested.emit(params)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

class adilImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "adil Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"] # Common formats

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = adilControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    def _handle_processing_request(self, params: dict):
        # Here, the module needs a way to trigger processing in the main app
        # The control widget now has a valid reference to the module manager
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Ensure 2D images are correctly shaped (e.g., handle grayscale vs RGB)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]: # RGB or RGBA
                # napari handles this well, but for processing, sometimes a single channel is needed
                pass
            elif image_data.ndim == 2: # Grayscale
                image_data = image_data[np.newaxis, :] # Add a channel dimension for consistency if desired
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            # Add more metadata: original_shape, file_size, etc.
            return True, image_data, metadata, None # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    @staticmethod
    def _get_dtype_max(dtype):
        """Returns the maximum representable value for the given dtype (1.0 for float types)."""
        if np.issubdtype(dtype, np.integer):
            return np.iinfo(dtype).max
        return 1.0

    @staticmethod
    def _homomorphic_filter_channel(channel: np.ndarray, cutoff: float, gamma_low: float, gamma_high: float, c: float) -> np.ndarray:
        """Applies homomorphic filtering to a single 2D channel."""
        im = channel.astype(float) + 1.0  # avoid log(0)
        im_log = np.log(im)

        rows, cols = im_log.shape
        F = np.fft.fftshift(np.fft.fft2(im_log))

        u = np.arange(-rows // 2, rows - rows // 2)
        v = np.arange(-cols // 2, cols - cols // 2)
        V, U = np.meshgrid(v, u)
        D = np.sqrt(U ** 2 + V ** 2)

        H = (gamma_high - gamma_low) * (1 - np.exp(-c * (D ** 2) / (cutoff ** 2))) + gamma_low

        G = H * F
        im_filtered_log = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
        im_filtered = np.exp(im_filtered_log) - 1.0
        return im_filtered

    def _tasseled_cap_transform(self, image_data: np.ndarray, dtype) -> np.ndarray:
        """Computes brightness, greenness and wetness bands using the Crist (1985)
        Tasseled Cap coefficients, truncated to the number of available bands."""
        if image_data.ndim != 3:
            print("Warning: Tasseled Cap Transformation requires a multi-band image.")
            return image_data

        coeffs = np.array([
            [0.3037, 0.2793, 0.4743, 0.5585, 0.5082, 0.1863],   # Brightness
            [-0.2848, -0.2435, -0.5436, 0.7243, 0.0840, -0.1800],  # Greenness
            [0.1509, 0.1973, 0.3279, 0.3406, -0.7112, -0.4572],   # Wetness
        ])

        num_bands = min(image_data.shape[2], coeffs.shape[1])
        coeffs = coeffs[:, :num_bands]

        input_float = image_data[:, :, :num_bands].astype(float)
        h, w, _ = input_float.shape
        flat = input_float.reshape(-1, num_bands)
        transformed = (flat @ coeffs.T).reshape(h, w, 3)

        max_val = self._get_dtype_max(dtype)
        result = np.zeros_like(transformed)
        for i in range(3):
            band = transformed[:, :, i]
            band_range = band.max() - band.min()
            band_range = band_range if band_range > 0 else 1.0
            result[:, :, i] = (band - band.min()) / band_range * max_val

        return result

    def _compute_ndvi(self, image_data: np.ndarray, red_band: int, nir_band: int, dtype) -> np.ndarray:
        """Computes the Normalized Difference Vegetation Index from the given Red and NIR bands."""
        if image_data.ndim != 3 or image_data.shape[2] <= max(red_band, nir_band):
            print("Warning: NDVI requires an image with the selected Red and NIR bands present.")
            return image_data

        red = image_data[:, :, red_band].astype(float)
        nir = image_data[:, :, nir_band].astype(float)

        denominator = nir + red
        denominator[denominator == 0] = 1e-6
        ndvi = (nir - red) / denominator

        max_val = self._get_dtype_max(dtype)
        scaled = (ndvi + 1.0) / 2.0 * max_val

        # Keep the same number of dimensions as the input so napari's existing
        # layer transform (built for image_data.ndim) doesn't break when the
        # layer's .data is reassigned. Replicate the single NDVI band across
        # the original channel count so it displays as a grayscale image.
        num_channels = image_data.shape[2]
        result = np.stack([scaled] * num_channels, axis=-1)
        return result

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()

        operation = params.get('operation')

        if operation == "Histogram Equalization":
            input_float = processed_data.astype(float)
            if input_float.ndim == 3 and input_float.shape[2] in [3, 4]:
                channels = []
                for i in range(input_float.shape[2]):
                    channels.append(skimage.exposure.equalize_hist(input_float[:, :, i]))
                equalized = np.stack(channels, axis=-1)
            else:
                equalized = skimage.exposure.equalize_hist(input_float)

            # equalize_hist returns values normalized to [0, 1]; rescale to the original dtype range
            max_val = self._get_dtype_max(image_data.dtype)
            processed_data = equalized * max_val

        elif operation == "Homomorphic Filter":
            cutoff = params.get('cutoff', 30.0)
            gamma_low = params.get('gamma_low', 0.5)
            gamma_high = params.get('gamma_high', 2.0)
            c = params.get('c', 1.0)

            input_float = processed_data.astype(float)
            if input_float.ndim == 3 and input_float.shape[2] in [3, 4]:
                channels = []
                for i in range(min(3, input_float.shape[2])):
                    channels.append(self._homomorphic_filter_channel(input_float[:, :, i], cutoff, gamma_low, gamma_high, c))
                if input_float.shape[2] == 4:
                    channels.append(input_float[:, :, 3])
                filtered = np.stack(channels, axis=-1)
            else:
                filtered = self._homomorphic_filter_channel(input_float, cutoff, gamma_low, gamma_high, c)

            # Normalize the filtered result back into the original data range
            filtered = filtered - filtered.min()
            filtered_range = filtered.max() if filtered.max() > 0 else 1.0
            max_val = self._get_dtype_max(image_data.dtype)
            processed_data = (filtered / filtered_range) * max_val

        elif operation == "Tasseled Cap Transformation":
            processed_data = self._tasseled_cap_transform(processed_data, image_data.dtype)

        elif operation == "NDVI":
            red_band = int(params.get('red_band', 0))
            nir_band = int(params.get('nir_band', 1))
            processed_data = self._compute_ndvi(processed_data, red_band, nir_band, image_data.dtype)

        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data