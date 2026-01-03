import os
import sys

# Fix DLL loading issue on Windows with conda environment
if sys.platform == 'win32':
    conda_env = os.path.dirname(sys.executable)  # Get the environment directory
    dll_path = os.path.join(conda_env, 'Library', 'bin')
    if os.path.exists(dll_path):
        try:
            os.add_dll_directory(dll_path)
        except (OSError, AttributeError):
            # Fallback for older Python versions or if add_dll_directory fails
            os.environ['PATH'] = dll_path + os.pathsep + os.environ.get('PATH', '')

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import glob
import argparse
from model_manager import ModelManager, CardDetection
from typing import List


class ImageAnnotator:
    """Utility class for drawing bounding boxes and labels"""

    def __init__(self):
        # Try to load a nice font
        try:
            self.font = ImageFont.truetype("arial.ttf", 18)
            self.small_font = ImageFont.truetype("arial.ttf", 14)
        except:
            self.font = ImageFont.load_default()
            self.small_font = ImageFont.load_default()

    def annotate_image(self, image: Image.Image, card_detections: List[CardDetection]) -> Image.Image:
        """
        Draw all card detections on an image

        Args:
            image: PIL Image
            card_detections: List[CardDetection]

        Returns:
            Annotated PIL Image
        """
        # Create a copy to avoid modifying original
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        for i, card in enumerate(card_detections):
            # Get bbox and color
            x1, y1, x2, y2 = card.bbox
            color_rgb = card.get_color_rgb()

            # Draw bounding box (3px width)
            for offset in range(3):
                draw.rectangle(
                    [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                    outline=color_rgb
                )

            # Prepare label text
            label_lines = [
                f"Card {i + 1}",
                f"Shape: {card.shape}",
                f"Fill: {card.fill}",
                f"Number: {card.number}",
                f"Conf: {card.confidence:.2f}"
            ]
            label_text = "\n".join(label_lines)

            # Calculate label background size
            # Use textbbox for accurate measurement
            bbox_test = draw.textbbox((0, 0), label_text, font=self.small_font)
            text_width = bbox_test[2] - bbox_test[0]
            text_height = bbox_test[3] - bbox_test[1]

            # Position label (above box if space, otherwise inside)
            label_x = x1
            label_y = y1 - text_height - 10
            if label_y < 0:  # Not enough space above
                label_y = y1 + 5  # Inside box instead

            # Draw semi-transparent background for label
            bg_padding = 5
            draw.rectangle(
                [label_x, label_y,
                 label_x + text_width + 2 * bg_padding,
                 label_y + text_height + 2 * bg_padding],
                fill=(0, 0, 0, 200)
            )

            # Draw text
            draw.multiline_text(
                (label_x + bg_padding, label_y + bg_padding),
                label_text,
                fill=(255, 255, 255),
                font=self.small_font
            )

        return annotated


class InferenceViewer:
    """Main GUI application for card inference viewing"""

    def __init__(self, root, args=None):
        self.root = root
        self.root.title("Set Card Inference Viewer")
        self.root.geometry("1400x900")

        # Initialize state
        self.input_folder = ""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_folder = os.path.join(script_dir, "output")
        self.image_files = []
        self.current_image_idx = -1
        self.current_image = None
        self.current_annotated_image = None
        self.current_detections = []
        self.photo_image = None

        # Model manager
        self.model_manager = ModelManager()
        self.models_loaded = False

        # Annotator
        self.annotator = ImageAnnotator()

        # Build UI
        self.build_ui()

        # Set default model paths
        self.set_default_model_paths()

        # Process command-line arguments
        if args:
            if args.input:
                self.input_folder = args.input
                self.load_folder_images(args.input)
            if args.output:
                self.output_folder = args.output

    def build_ui(self):
        """Build the GUI interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Top control panel
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        # Buttons
        ttk.Button(control_frame, text="Select Input Folder",
                   command=self.select_input_folder).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Run Batch Inference",
                   command=self.run_batch_inference).pack(side=tk.LEFT, padx=5)

        # Image name label (center)
        self.image_label = ttk.Label(control_frame, text="No image loaded",
                                      font=("Arial", 10, "bold"))
        self.image_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=20)

        # Progress indicator
        self.progress_label = ttk.Label(control_frame, text="0/0")
        self.progress_label.pack(side=tk.RIGHT, padx=5)

        # Content area
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # Canvas for image display
        canvas_frame = ttk.Frame(content_frame, borderwidth=2, relief="sunken")
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.canvas = tk.Canvas(canvas_frame, bg="gray20")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Right sidebar - info panel
        info_frame = ttk.Frame(content_frame, width=350)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y)
        info_frame.pack_propagate(False)

        # Instructions
        ttk.Label(info_frame, text="Instructions", font=("Arial", 12, "bold")).pack(pady=5)
        instructions = (
            "1. Click 'Select Input Folder'\n"
            "2. Navigate with Left/Right arrows\n"
            "3. Press 'S' to save current image\n"
            "4. Click 'Run Batch Inference' to\n"
            "   process all images\n\n"
            "Keyboard Shortcuts:\n"
            "Left Arrow - Previous image\n"
            "Right Arrow - Next image\n"
            "S - Save current image\n"
            "Q - Quit\n"
        )
        ttk.Label(info_frame, text=instructions, wraplength=330,
                  justify=tk.LEFT).pack(pady=10, padx=10)

        # Detection info display
        ttk.Separator(info_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        ttk.Label(info_frame, text="Detected Cards",
                  font=("Arial", 11, "bold")).pack(pady=5)

        # Scrollable text widget for detections
        text_frame = ttk.Frame(info_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.detection_text = tk.Text(text_frame, wrap=tk.WORD,
                                       yscrollcommand=scrollbar.set,
                                       height=15, width=40)
        self.detection_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.detection_text.yview)

        # Bottom navigation
        nav_frame = ttk.Frame(main_frame)
        nav_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(nav_frame, text="< Previous",
                   command=self.prev_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(nav_frame, text="Save Image",
                   command=self.save_current_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(nav_frame, text="Next >",
                   command=self.next_image).pack(side=tk.LEFT, padx=5)

        # Bind keyboard shortcuts
        self.root.bind("<Left>", lambda e: self.prev_image())
        self.root.bind("<Right>", lambda e: self.next_image())
        self.root.bind("s", lambda e: self.save_current_image())
        self.root.bind("S", lambda e: self.save_current_image())
        self.root.bind("q", lambda e: self.root.quit())
        self.root.bind("Q", lambda e: self.root.quit())

        # Window resize handler
        self._resize_job = None
        self.root.bind("<Configure>", self.on_window_resize)

    def set_default_model_paths(self):
        """Set default paths for all models"""
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        try:
            self.model_manager.set_model_paths(
                yolo_path=os.path.join(base, "checkpoints_20250416_195906", "best.pt"),
                color_path=os.path.join(base, "Classifier_Color", "classifier_output",
                                        "card_classifier_mobilenet_v3_small.pth"),
                shape_path=os.path.join(base, "Classifier_Shape", "classifier_output",
                                        "card_classifier_mobilenet_v3_small.pth"),
                fill_path=os.path.join(base, "Classifier_Fill", "classifier_output",
                                       "card_classifier_mobilenet_v3_small.pth"),
                number_path=os.path.join(base, "Classifier_Number", "classifier_output",
                                         "card_classifier_mobilenet_v3_small.pth")
            )
            self.models_loaded = True
            print("All model paths set successfully")
        except FileNotFoundError as e:
            messagebox.showerror("Model Loading Error", str(e))
            self.models_loaded = False

    def select_input_folder(self):
        """Select folder containing images to process"""
        folder = filedialog.askdirectory(title="Select Input Image Folder")
        if not folder:
            return

        self.load_folder_images(folder)

    def load_folder_images(self, folder):
        """Load all images from a folder"""
        self.input_folder = folder

        # Find all images
        self.image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']:
            self.image_files.extend(glob.glob(os.path.join(folder, ext)))

        if not self.image_files:
            messagebox.showwarning("No Images", "No image files found in selected folder.")
            return

        self.image_files.sort()
        messagebox.showinfo("Success", f"Found {len(self.image_files)} images")

        # Load first image
        self.current_image_idx = 0
        self.load_and_process_current_image()

    def load_and_process_current_image(self):
        """Load current image, run inference, annotate, and display"""
        if self.current_image_idx < 0 or self.current_image_idx >= len(self.image_files):
            return

        if not self.models_loaded:
            messagebox.showerror("Error", "Models not loaded. Cannot run inference.")
            return

        image_path = self.image_files[self.current_image_idx]

        # Update UI
        filename = os.path.basename(image_path)
        self.image_label.config(text=f"{filename} ({self.current_image_idx + 1}/{len(self.image_files)})")
        self.progress_label.config(text=f"{self.current_image_idx + 1}/{len(self.image_files)}")

        # Load image
        try:
            self.current_image = Image.open(image_path).convert('RGB')
        except Exception as e:
            messagebox.showerror("Image Load Error", f"Failed to load image:\n{str(e)}")
            return

        # Run inference
        try:
            print(f"Running inference on {filename}...")
            self.current_detections = self.model_manager.run_full_inference(image_path)

            # Annotate image
            self.current_annotated_image = self.annotator.annotate_image(
                self.current_image, self.current_detections
            )

            # Update detection info
            self.update_detection_info(self.current_detections)

            # Display
            self.update_canvas()

            print(f"Detected {len(self.current_detections)} cards")

        except Exception as e:
            messagebox.showerror("Inference Error", f"Failed to process image:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def update_detection_info(self, card_detections):
        """Update the detection info text widget"""
        self.detection_text.delete(1.0, tk.END)

        if not card_detections:
            self.detection_text.insert(tk.END, "No cards detected")
            return

        self.detection_text.insert(tk.END, f"Found {len(card_detections)} cards:\n\n")

        for i, card in enumerate(card_detections, 1):
            info = (f"Card {i}:\n"
                    f"  Color: {card.color}\n"
                    f"  Shape: {card.shape}\n"
                    f"  Fill: {card.fill}\n"
                    f"  Number: {card.number}\n"
                    f"  Confidence: {card.confidence:.3f}\n\n")
            self.detection_text.insert(tk.END, info)

    def update_canvas(self):
        """Update canvas with current annotated image"""
        if self.current_annotated_image is None:
            return

        # Get canvas size
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        if canvas_width <= 1:  # Not yet rendered
            self.root.update()
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()

        # Scale image to fit
        img_width, img_height = self.current_annotated_image.size
        scale = min(canvas_width / img_width, canvas_height / img_height)

        new_width = int(img_width * scale * 0.95)  # 95% to add padding
        new_height = int(img_height * scale * 0.95)

        resized = self.current_annotated_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        self.photo_image = ImageTk.PhotoImage(resized)

        # Clear and draw
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2,
                                 image=self.photo_image, anchor=tk.CENTER)

    def prev_image(self):
        """Navigate to previous image"""
        if self.current_image_idx > 0:
            self.current_image_idx -= 1
            self.load_and_process_current_image()

    def next_image(self):
        """Navigate to next image"""
        if self.current_image_idx < len(self.image_files) - 1:
            self.current_image_idx += 1
            self.load_and_process_current_image()

    def save_current_image(self):
        """Save currently displayed annotated image"""
        if self.current_annotated_image is None:
            messagebox.showwarning("No Image", "No image to save")
            return

        # Create output directory if needed
        os.makedirs(self.output_folder, exist_ok=True)

        # Generate output filename
        original_filename = os.path.basename(self.image_files[self.current_image_idx])
        base, ext = os.path.splitext(original_filename)
        output_filename = f"{base}_annotated{ext}"
        output_path = os.path.join(self.output_folder, output_filename)

        # Save
        self.current_annotated_image.save(output_path)
        messagebox.showinfo("Saved", f"Saved to:\n{output_path}")

    def run_batch_inference(self):
        """Run inference on all images and save results"""
        if not self.image_files:
            messagebox.showwarning("No Images", "Please select an input folder first")
            return

        if not self.models_loaded:
            messagebox.showerror("Error", "Models not loaded. Cannot run inference.")
            return

        # Create output directory
        os.makedirs(self.output_folder, exist_ok=True)

        # Progress window
        progress_window = tk.Toplevel(self.root)
        progress_window.title("Batch Processing")
        progress_window.geometry("400x150")
        progress_window.transient(self.root)
        progress_window.grab_set()

        ttk.Label(progress_window, text="Processing images...", font=("Arial", 12)).pack(pady=10)
        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_window, variable=progress_var, maximum=100)
        progress_bar.pack(fill=tk.X, padx=20, pady=10)
        status_label = ttk.Label(progress_window, text="Starting...")
        status_label.pack(pady=5)

        # Process all images
        total = len(self.image_files)
        successful = 0

        for i, image_path in enumerate(self.image_files):
            try:
                # Update progress
                progress_percent = (i / total) * 100
                progress_var.set(progress_percent)
                filename = os.path.basename(image_path)
                status_label.config(text=f"Processing {i + 1}/{total}: {filename}")
                progress_window.update()

                # Run inference
                card_detections = self.model_manager.run_full_inference(image_path)

                # Annotate
                image = Image.open(image_path).convert('RGB')
                annotated = self.annotator.annotate_image(image, card_detections)

                # Save
                base, ext = os.path.splitext(filename)
                output_path = os.path.join(self.output_folder, f"{base}_annotated{ext}")
                annotated.save(output_path)

                successful += 1
                print(f"Processed {i + 1}/{total}: {filename} ({len(card_detections)} cards)")

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

        # Complete
        progress_var.set(100)
        status_label.config(text="Complete!")
        progress_window.update()

        progress_window.destroy()

        messagebox.showinfo("Complete",
                            f"Processed {successful}/{total} images successfully.\n"
                            f"Saved to: {self.output_folder}")

        # Clear GPU cache
        self.model_manager.clear_cache()

    def on_window_resize(self, event):
        """Handle window resize"""
        if event.widget == self.root and hasattr(self, '_resize_job'):
            if self._resize_job:
                self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(100, self.update_canvas)


def main():
    parser = argparse.ArgumentParser(description="Set Card Inference Viewer")
    parser.add_argument("--input", type=str, help="Input folder containing images")
    parser.add_argument("--output", type=str, default=None,
                        help="Output folder for annotated images")
    parser.add_argument("--batch", action="store_true",
                        help="Run batch processing without GUI (not yet implemented)")

    args = parser.parse_args()

    root = tk.Tk()
    app = InferenceViewer(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
