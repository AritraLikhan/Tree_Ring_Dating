import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from skimage import measure
from scipy import ndimage as ndi


class Project_V2:
    def __init__(self, root):
        self.root = root
        self.root.title("Histogram Equalization & Otsu Thresholding")

        self.image_path = None
        self.original_image = None
        self.segmented_image = None
        self.equalized_image = None
        self.threshold_image = None
        self.otsu_value = None

        self._build_gui()

    def _build_gui(self):
        controls = tk.Frame(self.root)
        controls.pack(fill=tk.X, padx=10, pady=10)

        load_button = tk.Button(
            controls,
            text="Load Image",
            command=self.load_image,
            font=("Arial", 12),
            bg="#4CAF50",
            fg="white",
            padx=10,
            pady=5,
        )
        load_button.pack(side=tk.LEFT, padx=5)

        process_button = tk.Button(
            controls,
            text="Process Image",
            command=self.process_image,
            font=("Arial", 12),
            bg="#2196F3",
            fg="white",
            padx=10,
            pady=5,
        )
        process_button.pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(
            controls,
            text="Load an image to begin.",
            font=("Arial", 11),
        )
        self.status_label.pack(side=tk.LEFT, padx=10)

        self.figure = Figure(figsize=(10, 6))
        self.axes = [
            self.figure.add_subplot(321),
            self.figure.add_subplot(322),
            self.figure.add_subplot(323),
            self.figure.add_subplot(324),
            self.figure.add_subplot(325)
        ]
        for ax in self.axes:
            ax.axis("off")

        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def load_image(self):
        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff;*.tif"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Select an image", filetypes=filetypes)
        if not path:
            return

        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Error", "Unable to load the selected image.")
            return

        self.image_path = path
        self.original_image = image
        self.segmented_image = None
        self.equalized_image = None
        self.gamma_corrected_image = None
        self.opening_removed_image = None

        self.status_label.config(text="Image loaded. Click 'Process Image' to continue.")
        self._update_display()

    def process_image(self):
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return

        try:
            self.segmented_image = self._segment_tree(self.original_image)
        except ValueError as exc:
            messagebox.showerror("Segmentation Error", str(exc))
            return
        
        self.noise_removed_image = self.remove_noise(self.remove_noise(self.segmented_image))
        self.equalized_image = self._apply_histogram_equalization(self.noise_removed_image)
        self.gamma_corrected_image = self.apply_gamma_correction(self.equalized_image, gamma=1.5)
        self.gray_image = cv2.cvtColor(self.gamma_corrected_image, cv2.COLOR_BGR2GRAY)
        self.blurred = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        self.thresh = cv2.adaptiveThreshold(self.blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        self.opening_removed_image = self.apply_erosion(self.thresh)

        self.status_label.config(
            text="Processing complete."
        )
        self._update_display()

    def _segment_tree(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        binary_image, _ = self._apply_otsu_threshold(image_rgb)
        binary_image = binary_image > 0
        filled_image = ndi.binary_fill_holes(binary_image)
        labeled_image, num_features = ndi.label(filled_image)
        if num_features == 0:
            raise ValueError("No foreground regions detected.")

        regions = measure.regionprops(labeled_image)
        if not regions:
            raise ValueError("Unable to isolate primary region.")

        tree_region = max(regions, key=lambda region: region.area)
        tree_mask = labeled_image == tree_region.label
        tree_only = np.where(tree_mask[:, :, None], image_rgb, 255)
        return cv2.cvtColor(tree_only.astype(np.uint8), cv2.COLOR_RGB2BGR)

    def _apply_histogram_equalization(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8))
        equalized_l = clahe.apply(l_channel)

        merged_lab = cv2.merge((equalized_l, a_channel, b_channel))
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    def _apply_otsu_threshold(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        threshold_value, threshold_image = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return threshold_image, threshold_value

    def apply_gamma_correction(self, image, gamma=1.0):
        invGamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def remove_noise(self, image):
        image = cv2.medianBlur(image, 3)
        image = cv2.medianBlur(image, 5)
        return image

    def apply_erosion(self, image):
        _, binary_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        eroded_image = cv2.erode(binary_image, kernel, iterations=1)
        return eroded_image

    def _update_display(self):
        self.axes[0].clear()
        self.axes[1].clear()
        self.axes[2].clear()
        self.axes[3].clear()
        self.axes[4].clear()


        self.axes[0].set_title("Original", fontsize=10)
        if self.original_image is not None:
            rgb_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            self.axes[0].imshow(rgb_image)
        self.axes[0].axis("off")

        self.axes[1].set_title("Segmented", fontsize=10)
        if self.segmented_image is not None:
            rgb_segmented = cv2.cvtColor(self.segmented_image, cv2.COLOR_BGR2RGB)
            self.axes[1].imshow(rgb_segmented)
        self.axes[1].axis("off")

        self.axes[2].set_title("Histogram Equalized", fontsize=10)
        if self.equalized_image is not None:
            rgb_equalized = cv2.cvtColor(self.equalized_image, cv2.COLOR_BGR2RGB)
            self.axes[2].imshow(rgb_equalized)
        self.axes[2].axis("off")

        self.axes[3].set_title("Gamma Corrected", fontsize=10)
        if self.gamma_corrected_image is not None:
            rgb_gamma_corrected = cv2.cvtColor(self.gamma_corrected_image, cv2.COLOR_BGR2RGB)
            self.axes[3].imshow(rgb_gamma_corrected)
        self.axes[3].axis("off")


        self.axes[4].set_title("Eroded Version", fontsize=10)
        if self.opening_removed_image is not None:
            self.axes[4].imshow(self.opening_removed_image, cmap="gray")
        self.axes[4].axis("off")

        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = Project_V2(root)
    root.mainloop()
