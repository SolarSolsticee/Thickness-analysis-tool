#!/usr/bin/env python3

"""
Thickness Map Measurement Tool

A PyQt6 application to load 2D images or 3D volumes (TIF stacks or image sequences),
find the slice with the largest area, allow ROI selection, and compute a
morphological thickness map based on the distance transform.

Features:
- Loads 2D/3D data (TIF, PNG, JPG).
- Supports loading a folder of images as a 3D stack.
- Automatically finds the widest slice (largest object area) in 3D volumes.
- Orthogonal view switching (Axial, Sagittal, Coronal) for verification.
- Non-blocking computation using QThreads.
- Custom ROI selection (Ctrl+Drag) or full-image analysis by default.
- Generates a thickness map with a custom diverging colormap.
- Displays key statistics (mean, min, max, std) with pixel-to-mm conversion.
"""

import sys
import os
import re
import glob
from concurrent.futures import ThreadPoolExecutor

# --- Core Dependencies ---
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_fill_holes
import skimage.io
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.color import rgb2gray
from skimage.transform import resize
import cv2
import tifffile  # Explicitly import for plugin
import matplotlib.colors
import matplotlib.pyplot as plt

# --- PyQt6 Dependencies ---
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QGraphicsScene, QGraphicsView,
    QGraphicsPixmapItem, QGraphicsRectItem, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QSizePolicy, QProgressBar,
    QMessageBox, QDockWidget, QToolBar, QButtonGroup,
    QComboBox, QLineEdit  # <-- ADDED FOR FEATURE 3
)
from PyQt6.QtGui import (
    QImage, QPixmap, QPen, QColor, QAction, QIcon, QPainter, QActionGroup
)
from PyQt6.QtCore import (
    Qt, QRectF, QPointF, QObject, QThread, pyqtSignal, QSize, QEvent
)

# --- Constants ---
WORKER_ROLE = 1
ANALYSIS_WORKER_ROLE = 2
DIVERGING_COLORS = ['#0000FF', '#00FF00', '#FFFF00', '#FF0000']  # Blue -> Green -> Yellow -> Red

# --- ADDED FOR FEATURE 3 ---
CONVERSION_FACTORS = {
    '1k Large (35.6 µm)': 0.0356,
    '2k Med (17.8 µm)': 0.0178,
    '4k Small (8.9 µm)': 0.0089
}


# --- END MODIFICATION ---


# --- Worker Threads ---

class Worker(QThread):
    """
    Worker thread for non-blocking thickness computation.
    """
    result_ready = pyqtSignal(dict)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, slice_data, roi_rect_raw):
        super().__init__()
        self.slice_data = slice_data
        self.roi_rect = roi_rect_raw
        self.role = WORKER_ROLE

    def run(self):
        try:
            self.progress.emit(10)

            # 1. Normalize and threshold
            if self.slice_data.ndim == 3:
                # Convert to grayscale if it's RGB
                data_gray = rgb2gray(self.slice_data)
            else:
                data_gray = self.slice_data

            # Normalize to 0-255 int for Otsu if it's float
            if data_gray.dtype.kind == 'f':
                data_gray = (255 * (data_gray - data_gray.min()) / (data_gray.max() - data_gray.min())).astype(np.uint8)

            if data_gray.max() <= 1:  # Handle already binary images
                thresh = 0.5
            else:
                thresh = threshold_otsu(data_gray)

            binary_mask = data_gray > thresh
            binary_mask = binary_fill_holes(binary_mask)
            self.progress.emit(30)

            # 2. Compute full distance transform
            distance_map = distance_transform_edt(binary_mask)
            thickness_map = 2 * distance_map
            self.progress.emit(60)

            # 3. Create ROI mask
            h, w = thickness_map.shape
            x_start = max(0, int(self.roi_rect.left()))
            y_start = max(0, int(self.roi_rect.top()))
            x_end = min(w, int(self.roi_rect.right()))
            y_end = min(h, int(self.roi_rect.bottom()))

            roi_mask = np.zeros_like(binary_mask, dtype=bool)
            roi_mask[y_start:y_end, x_start:x_end] = True

            # Combine binary mask and ROI mask
            final_mask = binary_mask & roi_mask
            self.progress.emit(80)

            # 4. Get thickness values within the ROI
            thickness_roi_values = thickness_map[final_mask]

            if thickness_roi_values.size == 0:
                raise ValueError("No object found within the selected ROI.")

            # 5. Calculate statistics
            mean_val = np.mean(thickness_roi_values)
            min_val = np.min(thickness_roi_values)
            max_val = np.max(thickness_roi_values)
            std_val = np.std(thickness_roi_values)

            results = {
                "thickness_map": thickness_map,
                "binary_mask": binary_mask,
                "roi_mask": roi_mask,
                "thickness_roi_values": thickness_roi_values,
                "stats": {
                    "mean": mean_val,
                    "min": min_val,
                    "max": max_val,
                    "std": std_val,
                }
            }
            self.progress.emit(100)
            self.result_ready.emit(results)

        except Exception as e:
            self.error.emit(f"Computation Error: {e}")


# --- Custom Graphics View ---

class CustomGraphicsView(QGraphicsView):
    """
    Custom QGraphicsView for drawing ROIs.
    Emits signal: roi_changed(QRectF)
    """
    roi_changed = pyqtSignal(QRectF)

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

        self.roi_rect_item = QGraphicsRectItem()
        self.roi_rect_item.setPen(QPen(QColor(255, 0, 0, 200), 2, Qt.PenStyle.DashLine))
        self.roi_rect_item.setBrush(QColor(255, 0, 0, 50))
        self.roi_rect_item.setZValue(10)  # Ensure it's on top
        self.roi_rect_item.setVisible(False)
        self.scene().addItem(self.roi_rect_item)

        self.start_pos = None
        self.is_drawing = False

    def reset_roi(self):
        self.roi_rect_item.setVisible(False)
        self.roi_rect_item.setRect(QRectF())
        self.roi_changed.emit(QRectF())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.start_pos = self.mapToScene(event.pos())
            self.is_drawing = True
            self.roi_rect_item.setRect(QRectF(self.start_pos, self.start_pos))
            self.roi_rect_item.setVisible(True)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_drawing:
            current_pos = self.mapToScene(event.pos())
            rect = QRectF(self.start_pos, current_pos).normalized()
            self.roi_rect_item.setRect(rect)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.is_drawing:
            self.is_drawing = False
            final_rect = self.roi_rect_item.rect()

            # Snap to image boundaries
            scene_rect = self.scene().sceneRect()
            final_rect = final_rect.intersected(scene_rect)
            self.roi_rect_item.setRect(final_rect)

            self.roi_changed.emit(final_rect)
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Zoom in/out with mouse wheel."""
        if event.modifiers() != Qt.KeyboardModifier.ControlModifier:
            zoom_in_factor = 1.25
            zoom_out_factor = 1 / zoom_in_factor

            if event.angleDelta().y() > 0:
                self.scale(zoom_in_factor, zoom_in_factor)
            else:
                self.scale(zoom_out_factor, zoom_out_factor)
        else:
            # Propagate to parent to allow slider control
            super().wheelEvent(event)


# --- Main Application Window ---

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Thickness Map Measurement Tool")
        self.setGeometry(100, 100, 1200, 800)

        # --- Data ---
        self.raw_data = None  # Original loaded data (any orientation)
        self.original_image_data = None  # Normalized 3D volume (slices, H, W) or 2D image
        self.image_data = None  # *Currently viewed* 3D volume (transposed) or 2D image
        self.current_slice_data = None  # 2D numpy array being shown
        self.current_roi = QRectF()  # QRectF in scene coordinates
        self.current_orientation = 'axial'

        # --- Best Slice Data ---
        self.best_axial_slice = None
        self.best_sagittal_slice = None
        self.best_coronal_slice = None

        # --- Results ---
        self.thickness_map = None
        self.binary_mask = None
        self.roi_mask = None
        self.thickness_stats = {}

        # --- UI Components ---
        self.scene = QGraphicsScene(self)
        self.view = CustomGraphicsView(self.scene, self)
        self.pixmap_item = QGraphicsPixmapItem()
        self.overlay_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.scene.addItem(self.overlay_item)

        self.status_label = QLabel("Ready. Load an image or volume.")
        self.progress_bar = QProgressBar()

        self.stats_labels = {
            "mean": QLabel("Avg Thickness: N/A"),
            "min": QLabel("Min: N/A"),
            "max": QLabel("Max: N/A"),
            "std": QLabel("Std: N/A")
        }
        self.legend_label = QLabel()  # For colormap legend

        # --- Actions ---
        self.open_file_action = None
        self.open_folder_action = None
        self.run_action = None
        self.overlay_action = None
        self.axial_view_button = None
        self.sagittal_view_button = None
        self.coronal_view_button = None
        self.view_button_group = None

        # --- MODIFIED FOR FEATURE 3 ---
        self.convert_combo = None
        self.custom_convert_input = None
        self.conversion_factor = 1.0  # Default is 1.0 (pixels)
        self.units = "px"
        # --- END MODIFICATION ---

        # --- Threading ---
        self.worker = None

        self.setup_ui()

        # Load custom icons (if available)
        self.load_icons()

        # Connect signals
        self.view.roi_changed.connect(self.on_roi_changed)

    def setup_ui(self):
        self.setup_central_widget()
        self.setup_actions_and_toolbar()
        self.setup_docks()

        # Setup status bar
        status_bar = self.statusBar()
        status_bar.addWidget(self.status_label, 1)
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumSize(200, 15)
        status_bar.addPermanentWidget(self.progress_bar)

    def load_icons(self):
        """Try to load icons from Qt's built-in themes."""
        self.open_file_action.setIcon(QIcon.fromTheme("document-open"))
        self.open_folder_action.setIcon(QIcon.fromTheme("document-multiple"))
        self.run_action.setIcon(QIcon.fromTheme("media-playback-start"))
        self.overlay_action.setIcon(QIcon.fromTheme("object-visible"))

    def setup_central_widget(self):
        main_widget = QWidget()
        layout = QVBoxLayout()

        layout.addWidget(self.view)

        main_widget.setLayout(layout)
        self.setCentralWidget(main_widget)

        self.view.setBackgroundBrush(QColor(50, 50, 50))

    def setup_actions_and_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(24, 24))
        self.addToolBar(toolbar)

        # --- File Actions ---
        self.open_file_action = self.create_action(
            "Open File...", "document-open", self.open_file, "Open a single image or TIF stack"
        )
        self.open_folder_action = self.create_action(
            "Open File Stack...", "document-multiple", self.open_folder_stack, "Open a folder of image slices"
        )

        toolbar.addAction(self.open_file_action)
        toolbar.addAction(self.open_folder_action)
        toolbar.addSeparator()

        # --- Control Actions ---
        self.run_action = self.create_action(
            "Run Computation", "media-playback-start", self.run_computation, "Run thickness analysis on ROI"
        )
        self.run_action.setEnabled(False)
        toolbar.addAction(self.run_action)

        self.overlay_action = self.create_action(
            "Toggle Overlay", "object-visible", self.toggle_overlay, "Show/Hide thickness map", checkable=True
        )
        self.overlay_action.setChecked(True)
        self.overlay_action.setEnabled(False)
        toolbar.addAction(self.overlay_action)

    def setup_docks(self):
        # --- Stats Dock ---
        stats_dock = QDockWidget("Controls & Stats", self)
        stats_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)

        stats_widget = QWidget()
        stats_layout = QVBoxLayout()
        stats_layout.setContentsMargins(10, 10, 10, 10)

        # --- MODIFICATION FOR FEATURE 1 ---
        roi_hint_label = QLabel("<b>Hint:</b> Hold <b>Ctrl + Drag</b> to draw a custom ROI.")
        roi_hint_label.setWordWrap(True)
        stats_layout.addWidget(roi_hint_label)
        stats_layout.addSpacing(10)
        # --- END MODIFICATION ---

        # --- View Orientation Box (for verification) ---
        view_box = QFrame()
        view_box.setFrameShape(QFrame.Shape.StyledPanel)
        view_layout = QVBoxLayout()
        view_label = QLabel("View Orientation (Verification)")
        view_label.setStyleSheet("font-weight: bold;")
        view_layout.addWidget(view_label)

        self.view_button_group = QButtonGroup(self)
        self.view_button_group.setExclusive(True)

        self.axial_view_button = QPushButton("Axial")
        self.sagittal_view_button = QPushButton("Sagittal")
        self.coronal_view_button = QPushButton("Coronal")

        btn_hbox = QHBoxLayout()
        for btn in [self.axial_view_button, self.sagittal_view_button, self.coronal_view_button]:
            btn.setCheckable(True)
            btn.setEnabled(False)
            self.view_button_group.addButton(btn)
            btn_hbox.addWidget(btn)

        view_layout.addLayout(btn_hbox)
        view_box.setLayout(view_layout)

        # Connect signals
        self.axial_view_button.clicked.connect(lambda: self.set_view_orientation('axial'))
        self.sagittal_view_button.clicked.connect(lambda: self.set_view_orientation('sagittal'))
        self.coronal_view_button.clicked.connect(lambda: self.set_view_orientation('coronal'))

        stats_layout.addWidget(view_box)
        stats_layout.addSpacing(15)

        # --- MODIFICATION FOR FEATURE 3 ---
        convert_box = QFrame()
        convert_box.setFrameShape(QFrame.Shape.StyledPanel)
        convert_layout = QVBoxLayout()
        convert_label = QLabel("Pixel to MM Conversion")
        convert_label.setStyleSheet("font-weight: bold;")
        convert_layout.addWidget(convert_label)

        self.convert_combo = QComboBox()
        self.convert_combo.addItem("Pixels (No Conversion)", 1.0)  # User data is the factor
        self.convert_combo.addItem("Custom", "custom")

        # Add presets from constant
        for name, factor in CONVERSION_FACTORS.items():
            self.convert_combo.addItem(name, factor)

        self.custom_convert_input = QLineEdit()
        self.custom_convert_input.setPlaceholderText("Enter custom factor (e.g., 0.025)")
        self.custom_convert_input.setVisible(False)  # Hide by default

        convert_layout.addWidget(self.convert_combo)
        convert_layout.addWidget(self.custom_convert_input)
        convert_box.setLayout(convert_layout)
        stats_layout.addWidget(convert_box)
        stats_layout.addSpacing(15)

        # Connect signals
        self.convert_combo.currentIndexChanged.connect(self.on_conversion_changed)
        self.custom_convert_input.textChanged.connect(self.on_custom_conversion_changed)
        # --- END MODIFICATION ---

        # --- Stats Box ---
        stats_box = QFrame()
        stats_box.setFrameShape(QFrame.Shape.StyledPanel)
        s_layout = QVBoxLayout()

        stats_title = QLabel("Measurement Statistics")
        stats_title.setStyleSheet("font-weight: bold; font-size: 14px;")
        s_layout.addWidget(stats_title)

        for label in self.stats_labels.values():
            s_layout.addWidget(label)

        stats_box.setLayout(s_layout)
        stats_layout.addWidget(stats_box)
        stats_layout.addSpacing(15)

        # --- Legend ---
        # MODIFIED FOR FEATURE 3 (removed 'pixels' from title)
        legend_title = QLabel("Legend")
        legend_title.setStyleSheet("font-weight: bold;")
        stats_layout.addWidget(legend_title)

        self.legend_label.setMinimumSize(200, 50)
        self.legend_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.legend_label.setStyleSheet("border: 1px solid gray;")
        stats_layout.addWidget(self.legend_label)

        stats_layout.addStretch()  # Push everything to the top
        stats_widget.setLayout(stats_layout)
        stats_dock.setWidget(stats_widget)

        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, stats_dock)

    def create_action(self, text, icon_name, slot, tip, checkable=False):
        """Helper function to create a QAction."""
        action = QAction(text, self)
        action.setIcon(QIcon.fromTheme(icon_name))  # Use standard icons
        action.triggered.connect(slot)
        action.setStatusTip(tip)
        action.setToolTip(tip)
        if checkable:
            action.setCheckable(True)
        return action

    # --- File I/O ---

    def natural_sort_key(self, s):
        """Sort key for strings containing numbers."""
        return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image or TIF Stack", "",
            "Image Files (*.tif *.tiff *.png *.jpg *.jpeg);;All Files (*)"
        )
        if not file_path:
            return

        try:
            self.status_label.setText(f"Loading {os.path.basename(file_path)}...")
            # Use plugin='tifffile' for robust TIF stack reading
            data = skimage.io.imread(file_path, plugin='tifffile')

            self.on_data_loaded(data, file_path)

        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load file: {e}")
            self.status_label.setText("Load failed.")

    def open_folder_stack(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Image Slices", "",
            "Image Files (*.png *.jpg *.jpeg *.tif *.tiff);;All Files (*)"
        )
        if not files:
            return

        # Sort files using natural sort key
        files.sort(key=self.natural_sort_key)

        dir_path = os.path.dirname(files[0])
        self.status_label.setText(f"Loading {len(files)} slices from {os.path.basename(dir_path)}...")

        try:
            # Load images in parallel
            with ThreadPoolExecutor() as executor:
                # Read all images and stack them
                images = list(executor.map(skimage.io.imread, files))

            data = np.stack(images, axis=0)
            self.on_data_loaded(data, dir_path)

        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load image stack: {e}")
            self.status_label.setText("Stack load failed.")

    def on_data_loaded(self, data, source_path):
        """
        Common logic to handle newly loaded image data.
        This function will now trigger the AnalysisWorker for 3D data.
        """
        if data.size == 0:
            raise ValueError("Image data is empty.")

        self.raw_data = data  # Store the original loaded data
        self.status_label.setText(f"Loaded {self.raw_data.shape} from {os.path.basename(source_path)}")

        # --- MODIFIED FOR FEATURE 2 ---
        # Enable run action immediately, as we can now run on the full image
        self.run_action.setEnabled(True)
        # --- END MODIFICATION ---

        self.overlay_action.setEnabled(True)
        self.view.reset_roi()
        self.clear_results()

        # Disable 3D controls by default
        for btn in self.view_button_group.buttons():
            btn.setEnabled(False)

        if self.raw_data.ndim == 2:
            # --- 2D Grayscale Image ---
            self.image_data = self.raw_data
            self.original_image_data = self.raw_data
            self.current_slice_data = self.raw_data  # Set current slice
            print("Interpreting as 2D Grayscale image.")
            self.update_display()
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

        elif self.raw_data.ndim == 3:
            shape = self.raw_data.shape
            is_rgb = False

            # Check for 2D RGB/RGBA (channel is last dim)
            if shape[2] in (3, 4):
                is_rgb = True
            # Check for 2D RGB/RGBA (channel is first dim)
            elif shape[0] in (3, 4) and (shape[1] > 4 and shape[2] > 4):
                is_rgb = True

            if is_rgb:
                # --- 2D RGB/RGBA Image ---
                print(f"Interpreting as 2D RGB/RGBA image ({shape}).")
                self.image_data = self.raw_data
                self.original_image_data = self.raw_data
                self.current_slice_data = self.raw_data  # Set current slice
                self.update_display()
                self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

            else:
                # --- 3D Volume Stack ---
                print(f"Interpreting as 3D volume stack ({shape}).")

                # Guess slice dimension: usually the smallest of the 3
                slice_dim_index = np.argmin(shape)

                if slice_dim_index == 0:  # (slices, H, W)
                    original_dims = (0, 1, 2)
                elif slice_dim_index == 2:  # (H, W, slices) -> Transpose to (slices, H, W)
                    original_dims = (2, 0, 1)
                elif slice_dim_index == 1:  # (H, slices, W) -> Transpose to (slices, H, W)
                    original_dims = (1, 0, 2)

                self.original_image_data = np.transpose(self.raw_data, original_dims)
                print(f"Normalized to {self.original_image_data.shape} (slices, H, W)")

                # Enable view controls
                for btn in self.view_button_group.buttons():
                    btn.setEnabled(True)

                # Process the 3D data to find the 3 best slices
                try:
                    self.process_3d_data()
                    # Default to showing the Sagittal view first, per your snippet
                    self.sagittal_view_button.setChecked(True)
                    self.set_view_orientation('sagittal')
                    self.status_label.setText("Processed 3D volume. Showing best Sagittal slice.")
                except Exception as e:
                    self.on_worker_error(f"3D Process Error: {e}")

        elif self.raw_data.ndim > 3:
            # --- Hyperstack (e.g., 4D) ---
            print(f"Warning: Loaded hyperstack ({self.raw_data.shape}). Taking first 3 dimensions.")
            self.raw_data = self.raw_data[0]
            self.on_data_loaded(self.raw_data, source_path)  # Recursively call
            return

        else:
            # --- Other (e.g., 1D) ---
            self.image_data = self.raw_data
            self.original_image_data = self.raw_data
            self.current_slice_data = self.raw_data  # Set current slice
            self.update_display()
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def process_3d_data(self):
        """
        Analyzes the 3D volume (self.original_image_data) to find the
        best axial slice, then extracts the centered sagittal and coronal
        slices based on the provided logic.
        """
        if self.original_image_data is None:
            return

        image_stack = self.original_image_data  # (z, y, x)

        # Determine threshold (using 0 for binary, Otsu otherwise)
        if image_stack.max() <= 1:
            threshold = 0.5
        else:
            threshold = threshold_otsu(image_stack)

        # Find best axial slice
        print("Finding best axial slice...")
        areas = np.sum(image_stack > threshold, axis=(1, 2))
        best_axial_index = np.argmax(areas)
        self.best_axial_slice = image_stack[best_axial_index, :, :]

        # Find center of best axial slice
        horiz_proj = np.sum(self.best_axial_slice > threshold, axis=0)
        obj_x_coords = np.where(horiz_proj > 0)[0]
        center_x = int(np.median(obj_x_coords)) if obj_x_coords.size > 0 else image_stack.shape[2] // 2

        vert_proj = np.sum(self.best_axial_slice > threshold, axis=1)
        obj_y_coords = np.where(vert_proj > 0)[0]
        center_y = int(np.median(obj_y_coords)) if obj_y_coords.size > 0 else image_stack.shape[1] // 2

        print(f"Best axial slice: {best_axial_index}. Center point: ({center_x}, {center_y})")

        # Extract raw sagittal and coronal slices
        sagittal_raw = image_stack[:, :, center_x]  # (z, y)
        coronal_raw = image_stack[:, center_y, :]  # (z, x)

        # Pad slices to be the same width for consistent viewing
        max_width = max(sagittal_raw.shape[1], coronal_raw.shape[1])

        def pad_slice(slice_data, target_width):
            h, w = slice_data.shape
            if w >= target_width:
                return slice_data
            pad_width = target_width - w
            pad_left = pad_width // 2
            return np.pad(slice_data, ((0, 0), (pad_left, pad_width - pad_left)), 'constant')

        # Rotate 90 degrees twice (180 total) to orient correctly
        self.best_sagittal_slice = np.rot90(pad_slice(sagittal_raw, max_width), 2)
        self.best_coronal_slice = np.rot90(pad_slice(coronal_raw, max_width), 2)

    # --- View & Slice Control ---

    def set_view_orientation(self, orientation):
        """Swaps the current view between the three pre-computed best slices."""
        if self.best_axial_slice is None:
            return

        if orientation == self.current_orientation and self.current_slice_data is not None:
            return  # No change

        self.current_orientation = orientation
        self.status_label.setText(f"Viewing {orientation.capitalize()} slice.")

        if orientation == 'axial':
            self.current_slice_data = self.best_axial_slice
        elif orientation == 'sagittal':
            self.current_slice_data = self.best_sagittal_slice
        elif orientation == 'coronal':
            self.current_slice_data = self.best_coronal_slice

        self.clear_results()
        self.view.reset_roi()
        self.update_display()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def update_display(self):
        """Updates the QGraphicsScene with the current slice data."""
        if self.current_slice_data is None:
            return

        try:
            # Normalize and convert to QImage
            q_image = self.numpy_to_qimage(self.current_slice_data)
            pixmap = QPixmap.fromImage(q_image)

            self.pixmap_item.setPixmap(pixmap)

            # Reset scene rect to match new pixmap
            self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())

            # Reset overlay
            self.overlay_item.setPixmap(QPixmap())  # Clear pixmap
            self.overlay_item.setPos(0, 0)

            # If overlay is active, re-apply it
            if self.overlay_action.isChecked() and self.thickness_map is not None:
                self.apply_color_overlay()

        except Exception as e:
            print(f"Error in update_display: {e}")

    def on_roi_changed(self, roi_rect):
        # --- MODIFIED FOR FEATURE 2 ---
        self.current_roi = roi_rect
        # The run action is enabled if data is loaded,
        # regardless of whether the ROI is valid (as it will default to full image).
        self.run_action.setEnabled(self.current_slice_data is not None)
        self.clear_results()
        # --- END MODIFICATION ---

    def toggle_overlay(self):
        if self.overlay_action.isChecked():
            self.overlay_item.setVisible(True)
            self.legend_label.setVisible(True)
        else:
            self.overlay_item.setVisible(False)
            self.legend_label.setVisible(False)

    def clear_results(self):
        """Clear all computation results and overlays."""
        self.thickness_map = None
        self.binary_mask = None
        self.roi_mask = None
        self.thickness_stats = {}

        self.overlay_item.setPixmap(QPixmap())
        self.overlay_item.setVisible(self.overlay_action.isChecked())

        self.update_stats_display()
        self.legend_label.clear()
        self.legend_label.setToolTip("")

    # --- MODIFICATION FOR FEATURE 3 ---
    def on_conversion_changed(self, index):
        """Handles changes in the conversion dropdown."""
        data = self.convert_combo.itemData(index)

        if data == "custom":
            self.custom_convert_input.setVisible(True)
            # Trigger a re-read of the custom value
            self.on_custom_conversion_changed(self.custom_convert_input.text())
        else:
            self.custom_convert_input.setVisible(False)
            try:
                self.conversion_factor = float(data)
                self.units = "mm" if self.conversion_factor != 1.0 else "px"
            except ValueError:
                self.conversion_factor = 1.0
                self.units = "px"

        # If results exist, re-calculate and display stats
        if self.thickness_stats:
            self.update_stats_display()
            # Also need to update the legend
            if self.thickness_map is not None:
                self.apply_color_overlay()

    def on_custom_conversion_changed(self, text):
        """Handles changes in the custom conversion input."""
        try:
            factor = float(text)
            if factor > 0:
                self.conversion_factor = factor
                self.units = "mm"
            else:
                self.conversion_factor = 1.0
                self.units = "px"
        except ValueError:
            self.conversion_factor = 1.0
            self.units = "px"

        # If results exist, re-calculate and display stats
        if self.thickness_stats:
            self.update_stats_display()
            # Also need to update the legend
            if self.thickness_map is not None:
                self.apply_color_overlay()

    # --- END MODIFICATION ---

    # --- Computation ---

    def run_computation(self):
        if self.current_slice_data is None:
            QMessageBox.warning(self, "No Data", "No image slice is loaded.")
            return

        # --- MODIFICATION FOR FEATURE 2 ---
        roi_to_use = self.current_roi
        status_msg = "Running computation on ROI..."
        if not roi_to_use.isValid():
            roi_to_use = self.scene.sceneRect()
            if not roi_to_use.isValid():
                QMessageBox.warning(self, "No Image", "Cannot find image bounds.")
                return
            status_msg = "Running computation on full image..."
        # --- END MODIFICATION ---

        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Busy", "A computation is already in progress.")
            return

        self.status_label.setText(status_msg)  # Use new status message
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.run_action.setEnabled(False)

        # Create and start worker
        self.worker = Worker(self.current_slice_data.copy(), roi_to_use)  # Pass modified ROI
        self.worker.result_ready.connect(self.on_computation_finished)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.error.connect(self.on_worker_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_worker_error(self, error_msg):
        """Slot for worker errors."""
        self.progress_bar.setVisible(False)
        self.status_label.setText("Error.")
        QMessageBox.critical(self, "Worker Error", error_msg)
        self.run_action.setEnabled(True)

    def on_worker_finished(self):
        """Slot for when worker finishes (either success or error)."""
        self.progress_bar.setVisible(False)
        # --- MODIFIED FOR FEATURE 2 ---
        # Re-enable the run action as long as data is loaded
        self.run_action.setEnabled(self.current_slice_data is not None)
        # --- END MODIFICATION ---

        if self.worker and self.worker.role == WORKER_ROLE:
            self.worker = None

    def on_computation_finished(self, results):
        """Slot for successful computation."""
        self.thickness_map = results["thickness_map"]
        self.binary_mask = results["binary_mask"]
        self.roi_mask = results["roi_mask"]
        self.thickness_stats = results["stats"]

        self.status_label.setText("Computation complete.")
        self.progress_bar.setVisible(False)

        self.update_stats_display()
        self.apply_color_overlay()

    # --- Visualization ---

    def create_custom_colormap(self, mean_val, min_val, max_val):
        """
        Creates a Matplotlib colormap centered at green (mean_val).
        Blue = min_val, Green = mean_val, Red = max_val
        """
        if mean_val == min_val and mean_val == max_val:  # Single value
            return matplotlib.colors.ListedColormap(['#00FF00'])  # All green

        # Normalize node positions: 0.0 (min_val) -> 1.0 (max_val)
        nodes = [0.0]
        colors = [DIVERGING_COLORS[0]]  # Blue at min

        # Add green at mean
        if min_val < mean_val < max_val:
            mean_norm = (mean_val - min_val) / (max_val - min_val)
            nodes.append(mean_norm)
            colors.append(DIVERGING_COLORS[1])  # Green at mean
        elif mean_val <= min_val:
            nodes = [0.0]
            colors = [DIVERGING_COLORS[1]]  # Green at min
        elif mean_val >= max_val:
            nodes.append(1.0)
            colors.append(DIVERGING_COLORS[1])  # Green at max

        # Add Red at max
        if nodes[-1] != 1.0:
            nodes.append(1.0)
            colors.append(DIVERGING_COLORS[-1])  # Red at max

        # Create colormap
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "custom_diverging", list(zip(nodes, colors)), N=256
        )
        cmap.set_bad(color='black', alpha=0)  # Transparent for invalid (masked) values
        return cmap

    def apply_color_overlay(self):
        """Generates and applies the color overlay to the scene."""
        if self.thickness_map is None:
            return

        try:
            stats = self.thickness_stats
            mean_val = stats['mean']
            min_val = stats['min']
            max_val = stats['max']

            # 1. Create colormap
            cmap = self.create_custom_colormap(mean_val, min_val, max_val)

            # 2. Normalize data for colormap
            norm = matplotlib.colors.Normalize(vmin=min_val, vmax=max_val)

            # 3. Apply colormap
            # We only want to color the object *inside* the ROI
            object_in_roi_mask = self.binary_mask & self.roi_mask

            # Create an RGBA image
            rgba_overlay = cmap(norm(self.thickness_map))
            rgba_overlay = (rgba_overlay * 255).astype(np.uint8)

            # Set alpha to 0 *outside* the object_in_roi_mask
            rgba_overlay[~object_in_roi_mask] = [0, 0, 0, 0]

            # Set alpha for *inside* the mask (e.g., 50% opacity)
            alpha_value = int(0.6 * 255)  # 60% opacity
            rgba_overlay[object_in_roi_mask, 3] = alpha_value

            # 4. Convert to QImage and QPixmap
            h, w, _ = rgba_overlay.shape
            q_image = QImage(rgba_overlay.data, w, h, QImage.Format.Format_RGBA8888)
            pixmap = QPixmap.fromImage(q_image)

            self.overlay_item.setPixmap(pixmap)
            self.overlay_item.setPos(0, 0)
            self.overlay_item.setVisible(self.overlay_action.isChecked())

            # 5. Create Legend
            self.create_legend_image(cmap, norm, min_val, mean_val, max_val)

        except Exception as e:
            print(f"Error applying overlay: {e}")
            self.status_label.setText("Error applying overlay.")

    def create_legend_image(self, cmap, norm, min_val, mean_val, max_val):
        """Creates a colorbar legend and displays it in self.legend_label."""
        try:
            fig, ax = plt.subplots(figsize=(4, 0.5))
            fig.subplots_adjust(bottom=0.5)

            cb = matplotlib.colorbar.ColorbarBase(
                ax, cmap=cmap, norm=norm, orientation='horizontal'
            )

            # --- MODIFICATION FOR FEATURE 3 ---
            # Apply conversion factor for display
            factor = self.conversion_factor
            units = self.units

            # Set title on the legend itself
            cb.ax.set_title(f"Thickness ({units})", fontsize=10)

            # Set ticks at key locations
            ticks_px = sorted(list(set([min_val, mean_val, max_val])))
            ticks_converted = [t * factor for t in ticks_px]

            cb.set_ticks(ticks_px)  # Ticks are still in pixel space for the norm
            cb.set_ticklabels([f"{t:.2f}" for t in ticks_converted])  # But labels are converted
            # --- END MODIFICATION ---

            fig.patch.set_alpha(0.0)  # Transparent background
            ax.patch.set_alpha(0.0)

      
            # Hacky way to get buffer into a QImage. Matplotlib and Qt buffer formats differ.
            # A more robust way is saving to BytesIO, but this is often faster.
            # This is the correct, modern way to get the buffer
            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            q_image = QImage(buf, fig.canvas.get_width_height()[0], fig.canvas.get_width_height()[1],
                             QImage.Format.Format_RGBA8888)
            # --- END CORRECTION ---
            pixmap = QPixmap.fromImage(q_image)

            self.legend_label.setPixmap(pixmap.scaled(
                self.legend_label.width(), self.legend_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))

            plt.close(fig)  # Close the figure to save memory

        except Exception as e:
            print(f"Error creating legend: {e}")
            self.legend_label.setText("Legend Error")

    def update_stats_display(self):
        """Updates the stats panel with new data."""
        if not self.thickness_stats:
            for label in self.stats_labels.values():
                label.setText(label.text().split(':')[0] + ": N/A")
        else:
            s = self.thickness_stats
            # --- MODIFICATION FOR FEATURE 3 ---
            factor = self.conversion_factor
            units = self.units
            self.stats_labels["mean"].setText(f"Avg Thickness: {s['mean'] * factor:.2f} {units}")
            self.stats_labels["min"].setText(f"Min: {s['min'] * factor:.2f} {units}")
            self.stats_labels["max"].setText(f"Max: {s['max'] * factor:.2f} {units}")
            self.stats_labels["std"].setText(f"Std: {s['std'] * factor:.2f} {units}")
            # --- END MODIFICATION ---

    # --- Utility ---

    def numpy_to_qimage(self, array):
        """Converts a 2D or 3D numpy array to a QImage."""
        if array.ndim == 2:
            # Grayscale
            array_norm = self.normalize_to_uint8(array)
            h, w = array_norm.shape
            return QImage(array_norm.data, w, h, w, QImage.Format.Format_Grayscale8)

        elif array.ndim == 3:
            # RGB
            if array.shape[2] == 4:  # RGBA
                array_norm = self.normalize_to_uint8(array)
                h, w, _ = array_norm.shape
                return QImage(array_norm.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
            elif array.shape[2] == 3:  # RGB
                array_norm = self.normalize_to_uint8(array)
                h, w, _ = array_norm.shape
                return QImage(array_norm.data, w, h, w * 3, QImage.Format.Format_RGB888)
            else:
                # Treat as 3D stack, show first slice as grayscale
                return self.numpy_to_qimage(array[0])

        raise ValueError("Unsupported array shape for QImage conversion.")

    def normalize_to_uint8(self, array):
        """Normalize array to 0-255 uint8 for display."""
        if array.dtype == np.uint8:
            return array

        if array.max() == array.min():
            return np.zeros_like(array, dtype=np.uint8)

        if array.dtype.kind == 'f':
            array = (array - array.min()) / (array.max() - array.min())
            return (array * 255).astype(np.uint8)

        # Handle other int types (e.g., uint16)
        array = (array - array.min()) / (array.max() - array.min())
        return (array * 255).astype(np.uint8)

    # --- Event Handlers ---

    def resizeEvent(self, event):
        """Fit image to view on resize."""
        super().resizeEvent(event)
        if self.pixmap_item.pixmap():
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        """Handle wheel events for slider control."""
        # Propagate to view for zooming
        self.view.wheelEvent(event)
        event.accept()

    def closeEvent(self, event):
        """Ensure worker threads are stopped on close."""
        if self.worker and self.worker.isRunning():
            self.worker.terminate()
            self.worker.wait()
        event.accept()


# --- Main Execution ---

if __name__ == "__main__":
    # Handle high-DPI scaling
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)

    # Set a modern style (optional)
    try:
        import qdarkstyle

        app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
    except ImportError:
        print("qdarkstyle not found. Using default style.")
        app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())