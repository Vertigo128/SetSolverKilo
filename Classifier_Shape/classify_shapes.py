import os
import sys
import json
import glob
import shutil
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import csv
import yaml

class BoundingBox:
    """Class to handle bounding box operations"""
    @classmethod
    def from_yolo_format(cls, yolo_coords, img_width, img_height):
        """Create a bounding box from YOLO format [class_id, x_center, y_center, width, height]"""
        _, x_center, y_center, width, height = yolo_coords
        
        # Convert normalized coordinates to pixel coordinates
        x_center = x_center * img_width
        y_center = y_center * img_height
        width = width * img_width
        height = height * img_height
        
        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)
        
        return [x1, y1, x2, y2]


class CardClassifier:
    def __init__(self, root):
        self.root = root
        self.root.title("Set Card Shape Classifier")
        self.root.geometry("1200x800")
        
        # Initialize attributes
        self.yolo_dataset_dir = ""
        self.classification_dir = ""
        self.card_images = []
        self.current_image_idx = -1
        self.current_image = None
        self.current_image_path = ""
        self.photo_image = None
        self.scale_factor = 1.0
        self.classified_count = 0
        self.relabel_all = tk.BooleanVar(value=False)  
        self.current_shape = tk.StringVar(value="")  # Variable to store the selected color
        self.image_annotations = {}  # Dictionary to store image classifications
        self.annotations_file = ""
        
        # Create main frame
        self.main_frame = ttk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create top control frame
        self.control_frame = ttk.Frame(self.main_frame)
        self.control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Create buttons for file operations
        self.btn_yolo_dir = ttk.Button(self.control_frame, text="Set YOLO Dataset Directory", command=self.set_yolo_dataset_dir)
        self.btn_yolo_dir.pack(side=tk.LEFT, padx=5)
        
        self.btn_classification_dir = ttk.Button(self.control_frame, text="Set Classification Directory", command=self.set_classification_dir)
        self.btn_classification_dir.pack(side=tk.LEFT, padx=5)
        
        # Add re-label checkbox
        self.relabel_checkbox = ttk.Checkbutton(
            self.control_frame, 
            text="Re-Label Images", 
            variable=self.relabel_all,
            command=self.update_image_list
        )
        self.relabel_checkbox.pack(side=tk.LEFT, padx=5)
        
        # Add image name label in the center
        self.image_name_label = ttk.Label(self.control_frame, text="No image loaded", font=("Arial", 10))
        self.image_name_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        
        # Create progress indicator
        self.progress_frame = ttk.Frame(self.control_frame)
        self.progress_frame.pack(side=tk.RIGHT, padx=5)
        
        self.progress_label = ttk.Label(self.progress_frame, text="Progress: 0/0")
        self.progress_label.pack(side=tk.LEFT, padx=5)
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, orient=tk.HORIZONTAL, length=200, mode='determinate')
        self.progress_bar.pack(side=tk.LEFT, padx=5)
        
        # Create main content frame with canvas on left and controls on right
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create canvas for image display
        self.canvas_frame = ttk.Frame(self.content_frame, borderwidth=2, relief="groove")
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.canvas = tk.Canvas(self.canvas_frame, bg="lightgray")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Create classification control frame with fixed width
        self.classification_frame = ttk.Frame(self.content_frame, width=300)
        self.classification_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        self.classification_frame.pack_propagate(False)
        
        # Create instruction label
        instruction_text = ("Instructions:\n\n" 
                            "1. Select the YOLO dataset directory containing your labeled cards\n" 
                            "2. Select a classification directory to save the results\n" 
                            "3. For each card, choose the shape (Oval, Diamond, or Squiggle)\n" 
                            "4. Press Enter or click 'Classify' to confirm\n" 
                            "5. Navigate with Left/Right arrows\n\n" 
                            "Keyboard Shortcuts:\n" 
                            "O - Select Oval\n" 
                            "D - Select Diamond\n" 
                            "S - Select Squiggle\n" 
                            "Enter - Confirm classification\n" 
                            "Right Arrow - Save and next image\n" 
                            "Left Arrow - Previous image\n" 
                            "Space - Skip current image")
        self.instruction_label = ttk.Label(self.classification_frame, text=instruction_text, wraplength=280, justify=tk.LEFT)
        self.instruction_label.pack(fill=tk.X, pady=10, padx=5)
        
        # Create radio buttons for color selection
        self.shapes_frame = ttk.LabelFrame(self.classification_frame, text="Shape")
        self.shapes_frame.pack(fill=tk.X, pady=10, padx=5)
        
        self.radio_oval = ttk.Radiobutton(self.shapes_frame, text="Oval", variable=self.current_shape, value="Oval")
        self.radio_oval.pack(anchor=tk.W, padx=20, pady=5)
        
        self.radio_diamond = ttk.Radiobutton(self.shapes_frame, text="Diamond", variable=self.current_shape, value="Diamond")
        self.radio_diamond.pack(anchor=tk.W, padx=20, pady=5)
        
        self.radio_squiggle = ttk.Radiobutton(self.shapes_frame, text="Squiggle", variable=self.current_shape, value="Squiggle")
        self.radio_squiggle.pack(anchor=tk.W, padx=20, pady=5)
        
        # Classification button
        self.btn_classify = ttk.Button(self.classification_frame, text="Classify", command=self.save_classification)
        self.btn_classify.pack(fill=tk.X, pady=10, padx=5)
        
        # Create navigation buttons frame
        self.nav_frame = ttk.Frame(self.classification_frame)
        self.nav_frame.pack(fill=tk.X, pady=10, padx=5)
        
        # Create a frame for the navigation buttons to ensure proper layout
        self.nav_buttons_frame = ttk.Frame(self.nav_frame)
        self.nav_buttons_frame.pack(fill=tk.X, expand=True)
        
        self.btn_prev = ttk.Button(self.nav_buttons_frame, text="Previous", command=self.prev_image)
        self.btn_prev.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))
        
        self.btn_skip = ttk.Button(self.nav_buttons_frame, text="Skip", command=self.skip_image)
        self.btn_skip.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        
        self.btn_next = ttk.Button(self.nav_buttons_frame, text="Next", command=self.next_image)
        self.btn_next.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))
        
        self.btn_finish = ttk.Button(self.classification_frame, text="Finish & Export", command=self.finish_and_export)
        self.btn_finish.pack(fill=tk.X, pady=10, padx=5)
        
        # Stats frame
        self.stats_frame = ttk.LabelFrame(self.classification_frame, text="Dataset Stats")
        self.stats_frame.pack(fill=tk.X, pady=10, padx=5)
        
        self.stats_label = ttk.Label(self.stats_frame, text="Not loaded yet", justify=tk.LEFT)
        self.stats_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Set up keyboard shortcuts
        self.root.bind("<Left>", lambda e: self.prev_image())
        self.root.bind("<Right>", lambda e: self.next_image())
        self.root.bind("<space>", lambda e: self.skip_image())
        self.root.bind("<Return>", lambda e: self.save_classification())
        self.root.bind("o", lambda e: self.current_shape.set("Oval"))
        self.root.bind("d", lambda e: self.current_shape.set("Diamond"))
        self.root.bind("s", lambda e: self.current_shape.set("Squiggle"))
        
        # Handle window resize events
        self.root.bind("<Configure>", self.on_window_resize)
        
        # Make sure widgets are initially disabled until directories are set
        self.update_ui_state()

    
    def set_yolo_dataset_dir(self):
        """Set YOLO dataset directory"""
        yolo_dir = filedialog.askdirectory(title="Select YOLO Dataset Directory")
        if not yolo_dir:
            return
            
        # Validate that this is a YOLO dataset directory
        if not os.path.exists(os.path.join(yolo_dir, "images")) or not os.path.exists(os.path.join(yolo_dir, "labels")):
            messagebox.showwarning("Invalid Directory", "This doesn't appear to be a valid YOLO dataset directory. "
                                   "It should contain 'images' and 'labels' subdirectories.")
            return
            
        self.yolo_dataset_dir = yolo_dir
        messagebox.showinfo("Success", f"YOLO dataset directory set to:\n{self.yolo_dataset_dir}")
        
        # If classification directory is also set, start processing
        if self.classification_dir:
            self.process_yolo_dataset()
    
    def set_classification_dir(self):
        """Set classification output directory"""
        classification_dir = filedialog.askdirectory(title="Select Classification Directory")
        if not classification_dir:
            return
            
        self.classification_dir = classification_dir
        
        # Create necessary subdirectories
        os.makedirs(os.path.join(self.classification_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.classification_dir, "Oval"), exist_ok=True)
        os.makedirs(os.path.join(self.classification_dir, "Diamond"), exist_ok=True)
        os.makedirs(os.path.join(self.classification_dir, "Squiggle"), exist_ok=True)
        
        # Set up annotations file path
        self.annotations_file = os.path.join(self.classification_dir, "classifications.csv")
        
        # Load existing classifications if any
        self.load_classifications()
        
        messagebox.showinfo("Success", f"Classification directory set to:\n{self.classification_dir}")
        
        # If YOLO directory is also set, start processing
        if self.yolo_dataset_dir:
            self.process_yolo_dataset()
    
    def process_yolo_dataset(self):
        """Process the YOLO dataset to extract card images"""
        if not self.yolo_dataset_dir or not self.classification_dir:
            return
            
        # Find all images and labels in the YOLO dataset (both train and val)
        card_images = []
        label_files = []
        
        for subset in ["train", "val"]:
            img_dir = os.path.join(self.yolo_dataset_dir, "images", subset)
            label_dir = os.path.join(self.yolo_dataset_dir, "labels", subset)
            
            if not os.path.exists(img_dir) or not os.path.exists(label_dir):
                continue
                
            # Find all image files
            extensions = ('*.jpg', '*.jpeg', '*.png')
            for ext in extensions:
                image_paths = glob.glob(os.path.join(img_dir, ext))
                for img_path in image_paths:
                    img_name = os.path.splitext(os.path.basename(img_path))[0]
                    label_path = os.path.join(label_dir, f"{img_name}.txt")
                    
                    if os.path.exists(label_path):
                        card_images.append(img_path)
                        label_files.append(label_path)
        
        if not card_images:
            messagebox.showwarning("No Data", "No labeled images found in the YOLO dataset.")
            return
        
        # Process each image and extract card regions
        saved_count = 0
        for i, (img_path, label_path) in enumerate(zip(card_images, label_files)):
            try:
                # Load the image
                image = Image.open(img_path)
                img_width, img_height = image.size
                
                # Load the label file
                with open(label_path, 'r') as f:
                    for line_idx, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                            
                        values = list(map(float, line.split()))
                        if len(values) == 5:  # class_id, x_center, y_center, width, height
                            # Convert to pixel coordinates
                            x1, y1, x2, y2 = BoundingBox.from_yolo_format(values, img_width, img_height)
                            
                            # Add some padding
                            padding = 5
                            x1 = max(0, x1 - padding)
                            y1 = max(0, y1 - padding)
                            x2 = min(img_width, x2 + padding)
                            y2 = min(img_height, y2 + padding)
                            
                            # Extract the card region
                            card_img = image.crop((x1, y1, x2, y2))
                            
                            # Create a unique identifier for this card
                            img_basename = os.path.splitext(os.path.basename(img_path))[0]
                            card_id = f"{img_basename}_card{line_idx}"
                            
                            # Save the card image if it doesn't exist already
                            card_output_path = os.path.join(self.classification_dir, "images", f"{card_id}.jpg")
                            if not os.path.exists(card_output_path) or self.relabel_all.get():
                                card_img.save(card_output_path, "JPEG")
                                saved_count += 1
                            
                            # Add to the list of cards to classify
                            if card_output_path not in self.card_images:
                                self.card_images.append(card_output_path)
            
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
                
        print(f"Processed {len(card_images)} images, extracted {len(self.card_images)} card regions")
        print(f"Saved {saved_count} new card images")
        
        # Update the image list based on the relabel setting
        self.update_image_list()
        
        # Load the first image
        if self.card_images:
            self.current_image_idx = -1
            self.load_next_image()
        
        # Update UI state
        self.update_ui_state()
        self.update_stats()
    
    def load_classifications(self):
        """Load existing classifications from CSV file"""
        self.image_annotations = {}
        
        if not self.annotations_file or not os.path.exists(self.annotations_file):
            return
            
        try:
            with open(self.annotations_file, 'r', newline='') as f:
                reader = csv.reader(f)
                next(reader, None)  # Skip header
                for row in reader:
                    if len(row) >= 2:
                        image_path = row[0]
                        shape = row[1]
                        self.image_annotations[image_path] = shape
                        
            print(f"Loaded {len(self.image_annotations)} existing classifications")
        except Exception as e:
            print(f"Error loading classifications: {str(e)}")
    
    def save_classifications(self):
        """Save all classifications to CSV file"""
        if not self.annotations_file:
            return
            
        try:
            with open(self.annotations_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["image_path", "shape"])
                for img_path, shape in self.image_annotations.items():
                    writer.writerow([img_path, shape])
                    
            print(f"Saved {len(self.image_annotations)} classifications to {self.annotations_file}")
        except Exception as e:
            print(f"Error saving classifications: {str(e)}")
    
    def update_image_list(self):
        """Update the list of images to process based on relabel checkbox"""
        if not self.card_images:
            return
            
        if not self.relabel_all.get():
            # Only include unclassified images
            filtered_images = []
            for path in self.card_images:
                if path not in self.image_annotations:
                    filtered_images.append(path)
            
            self.card_images = filtered_images
            print(f"Filtered to {len(self.card_images)} unclassified images")
        else:
            # Include all images
            print(f"Processing all {len(self.card_images)} images")
        
        # Reset current index and update progress
        self.current_image_idx = -1
        self.update_progress()
    
    def load_next_image(self):
        """Load the next image in the sequence"""
        if not self.card_images:
            return False
            
        self.current_image_idx += 1
        
        if self.current_image_idx >= len(self.card_images):
            messagebox.showinfo("Complete", "All images have been processed!")
            self.current_image_idx = len(self.card_images) - 1  # Stay on last image
            return False
            
        result = self.load_current_image()
        self.update_ui_state()
        return result
    
    def load_current_image(self):
        """Load the current image"""
        if self.current_image_idx < 0 or self.current_image_idx >= len(self.card_images):
            return False
            
        self.current_image_path = self.card_images[self.current_image_idx]
        
        try:
            # Load the image
            self.current_image = Image.open(self.current_image_path)
            
            # Update image name label
            filename = os.path.basename(self.current_image_path)
            self.image_name_label.config(text=f"Current image: {filename} (Index: {self.current_image_idx})")
            
            # Update canvas
            self.update_canvas()
            
            # Set current classification if available
            if self.current_image_path in self.image_annotations:
                self.current_shape.set(self.image_annotations[self.current_image_path])
            else:
                self.current_shape.set("")  # Reset to no selection
            
            # Update progress
            self.update_progress()
            
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
            return False
    
    def update_canvas(self):
        """Update the canvas with the current image"""
        if self.current_image is None:
            return
            
        # Calculate scale to fit in canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:  # Canvas not yet realized
            self.root.update()
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
        
        img_width, img_height = self.current_image.size
        width_scale = canvas_width / img_width
        height_scale = canvas_height / img_height
        self.scale_factor = min(width_scale, height_scale)
        
        # Resize the image
        new_width = int(img_width * self.scale_factor)
        new_height = int(img_height * self.scale_factor)
        
        self.resized_image = self.current_image.resize((new_width, new_height), Image.LANCZOS)
        self.photo_image = ImageTk.PhotoImage(self.resized_image)
        
        # Clear everything from canvas first
        self.canvas.delete("all")
        
        # Draw the image
        self.canvas.config(width=new_width, height=new_height)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
    
    def save_classification(self):
        """Save the current classification"""
        if not self.current_image_path or self.current_shape.get() == "":
            messagebox.showinfo("Selection Required", "Please select a shape (Oval, Diamond, or Squiggle).")
            return
            
        color = self.current_shape.get()
        
        # Save to annotations dictionary
        self.image_annotations[self.current_image_path] = color
        
        # Copy to the corresponding class directory
        self.copy_to_class_dir(self.current_image_path, color)
        
        # Save all classifications to file
        self.save_classifications()
        
        # Increment classified count
        self.classified_count += 1
        
        # Go to next image
        self.next_image()
        
        # Update stats
        self.update_stats()
    
    def copy_to_class_dir(self, image_path, color):
        """Copy the image to the corresponding class directory"""
        if not self.classification_dir:
            return
            
        try:
            dest_dir = os.path.join(self.classification_dir, str(color))
            dest_path = os.path.join(dest_dir, os.path.basename(image_path))
            
            # Copy the image file
            shutil.copy2(image_path, dest_path)
        except Exception as e:
            print(f"Error copying to class directory: {str(e)}")
    
    def prev_image(self):
        """Go to the previous image"""
        if self.current_image_idx > 0:
            self.current_image_idx -= 1
            self.load_current_image()
            self.update_ui_state()
    
    def next_image(self):
        """Go to the next image"""
        self.load_next_image()
        self.update_ui_state()
    
    def skip_image(self):
        """Skip the current image without classifying"""
        self.load_next_image()
        self.update_ui_state()
    
    def update_progress(self):
        """Update the progress indicators"""
        if not self.card_images:
            self.progress_label.config(text="Progress: 0/0")
            self.progress_bar["value"] = 0
            return
            
        current = self.current_image_idx + 1
        total = len(self.card_images)
        
        self.progress_label.config(text=f"Progress: {current}/{total}")
        self.progress_bar["maximum"] = total
        self.progress_bar["value"] = current
    
    def update_ui_state(self):
        """Update the state of UI elements based on current application state"""
        image_loaded = self.current_image is not None
        dirs_set = bool(self.yolo_dataset_dir and self.classification_dir)
        
        # Navigation buttons
        self.btn_prev["state"] = "normal" if self.current_image_idx > 0 else "disabled"
        self.btn_next["state"] = "normal" if (image_loaded and self.current_image_idx < len(self.card_images) - 1) else "disabled"
        self.btn_skip["state"] = "normal" if image_loaded else "disabled"
        
        # Classification controls
        self.radio_oval["state"] = "normal" if image_loaded else "disabled"
        self.radio_diamond["state"] = "normal" if image_loaded else "disabled"
        self.radio_squiggle["state"] = "normal" if image_loaded else "disabled"
        self.btn_classify["state"] = "normal" if image_loaded else "disabled"
        
        # Finish button
        self.btn_finish["state"] = "normal" if dirs_set else "disabled"
    
    def on_window_resize(self, event):
        """Handle window resize events"""
        # Only process resize events from the main window, not child widgets
        if event.widget == self.root:
            # Debounce the resize event to avoid excessive redraws
            if hasattr(self, '_resize_job'):
                self.root.after_cancel(self._resize_job)
            self._resize_job = self.root.after(100, self.update_canvas)
    
    def update_stats(self):
        """Update the dataset statistics"""
        if not self.classification_dir:
            return
            
        # Count images in each class directory
        oval_count = len(glob.glob(os.path.join(self.classification_dir, "Oval", "*.jpg")))
        diamond_count = len(glob.glob(os.path.join(self.classification_dir, "Diamond", "*.jpg")))
        squiggle_count = len(glob.glob(os.path.join(self.classification_dir, "Squiggle", "*.jpg")))
        total_count = oval_count + diamond_count + squiggle_count

        stats_text = (f"Oval: {oval_count}\n"
                      f"Diamond: {diamond_count}\n"
                      f"Squiggle: {squiggle_count}\n"
                      f"Total: {total_count}")
        
        self.stats_label.config(text=stats_text)
    
    def prepare_training_dataset(self):
        """Prepare train/val split for the dataset"""
        if not self.classification_dir:
            return
            
        # Create train/val directories
        train_dir = os.path.join(self.classification_dir, "train")
        val_dir = os.path.join(self.classification_dir, "val")
        
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        
        # Create class subdirectories in train/val
        for cls in ["Oval", "Diamond", "Squiggle"]:
            os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
            os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        # For each class, split data 80/20 for train/val
        for cls in ["Oval", "Diamond", "Squiggle"]:
            src_dir = os.path.join(self.classification_dir, cls)
            images = glob.glob(os.path.join(src_dir, "*.jpg"))
            
            # Shuffle images
            np.random.shuffle(images)
            
            # Split
            split_idx = int(len(images) * 0.8)
            train_images = images[:split_idx]
            val_images = images[split_idx:]
            
            # Copy to train directory
            for img_path in train_images:
                img_name = os.path.basename(img_path)
                dest_path = os.path.join(train_dir, cls, img_name)
                shutil.copy2(img_path, dest_path)
                
            # Copy to val directory
            for img_path in val_images:
                img_name = os.path.basename(img_path)
                dest_path = os.path.join(val_dir, cls, img_name)
                shutil.copy2(img_path, dest_path)
                
        print(f"Dataset prepared with train/val split")
    
    def create_dataset_yaml(self):
        """Create a YAML file for the dataset"""
        if not self.classification_dir:
            return
            
        yaml_path = os.path.join(self.classification_dir, "dataset.yaml")
        
        dataset_config = {
            "path": self.classification_dir,
            "train": "train",
            "val": "val",
            "test": "",
            "names": {
                0: "Oval",
                1: "Diamond",
                2: "Squiggle"
            }
        }
        
        with open(yaml_path, "w") as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
            
        print(f"Created dataset YAML at {yaml_path}")
    
    def finish_and_export(self):
        """Finish classification and export dataset for training"""
        if not self.classification_dir:
            messagebox.showwarning("No Directory", "Please set a classification directory first.")
            return
            
        # Save any pending classifications
        self.save_classifications()
        
        # Create dataset structure for training
        self.prepare_training_dataset()
        
        # Create a dataset.yaml file for training
        self.create_dataset_yaml()
        
        # Update stats one last time
        self.update_stats()
        
        # Show completion message with class distribution
        oval_count = len(glob.glob(os.path.join(self.classification_dir, "Oval", "*.jpg")))
        diamond_count = len(glob.glob(os.path.join(self.classification_dir, "Diamond", "*.jpg")))
        squiggle_count = len(glob.glob(os.path.join(self.classification_dir, "Squiggle", "*.jpg")))
        total_count = oval_count + diamond_count + squiggle_count

        message = (f"Classification complete!\n\n"
                  f"Dataset Statistics:\n"
                  f"Oval: {oval_count}\n"
                  f"Diamond: {diamond_count}\n"
                  f"Squiggle: {squiggle_count}\n"
                  f"Total: {total_count}\n\n"
                  f"Dataset saved to: {self.classification_dir}\n"
                  f"You can now train a classifier with this data.")
        
        messagebox.showinfo("Classification Complete", message)
        
        # Suggest training commands
        self.show_training_commands()
    
    def show_training_commands(self):
        """Show suggested commands for training a classifier"""
        classification_dir = os.path.abspath(self.classification_dir)
        
        training_msg = (
            "Training Commands:\n\n"
            "For PyTorch training using MobileNetV3:\n\n"
            "```python\n"
            "import torch\n"
            "import torchvision.models as models\n"
            "from torchvision import transforms\n"
            "from torch.utils.data import DataLoader\n"
            "from torchvision.datasets import ImageFolder\n\n"
            
            "# Create data loaders using the prepared dataset\n"
            f"train_dir = '{classification_dir}/train'\n"
            f"val_dir = '{classification_dir}/val'\n\n"
            
            "# Define transforms for data augmentation and normalization\n"
            "data_transforms = {\n"
            "    'train': transforms.Compose([\n"
            "        transforms.RandomResizedCrop(224),\n"
            "        transforms.RandomHorizontalFlip(),\n"
            "        transforms.ColorJitter(brightness=0.1, contrast=0.1),\n"
            "        transforms.ToTensor(),\n"
            "        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])\n"
            "    ]),\n"
            "    'val': transforms.Compose([\n"
            "        transforms.Resize(256),\n"
            "        transforms.CenterCrop(224),\n"
            "        transforms.ToTensor(),\n"
            "        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])\n"
            "    ]),\n"
            "}\n\n"
            
            "# Create datasets and dataloaders\n"
            "train_dataset = ImageFolder(train_dir, data_transforms['train'])\n"
            "val_dataset = ImageFolder(val_dir, data_transforms['val'])\n\n"
            
            "train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)\n"
            "val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)\n\n"
            
            "# Load a pre-trained MobileNetV3 model\n"
            "model = models.mobilenet_v3_small(pretrained=True)\n\n"
            
            "# Modify the final classifier layer for our 3-class problem\n"
            "num_classes = 3\n"
            "model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)\n\n"
            
            "# Move model to the appropriate device\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "model = model.to(device)\n\n"
            
            "# Define loss function and optimizer\n"
            "criterion = torch.nn.CrossEntropyLoss()\n"
            "optimizer = torch.optim.Adam(model.parameters(), lr=0.001)\n"
            "scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)\n\n"
            
            "# Train the model\n"
            "num_epochs = 25\n"
            "# (Training loop code would go here)\n"
            "```\n\n"
            
            "Alternatively, you can use the provided training script:\n"
            "```bash\n"
            f"python train_card_classifier.py --data_dir {classification_dir} --model mobilenet_v3_small --num_epochs 25\n"
            "```\n\n"
            
            "You can also directly use YOLOv8's classifier:\n"
            "```python\n"
            "from ultralytics import YOLO\n\n"
            "# Start with a pretrained YOLO model for classification\n"
            "model = YOLO('yolov8n-cls.pt')\n\n"
            f"# Train the model on your dataset\n"
            f"results = model.train(data='{classification_dir}/dataset.yaml', epochs=100, imgsz=224)\n"
            "```"
        )
        
        messagebox.showinfo("Training Commands", training_msg)


def main():
    root = tk.Tk()
    app = CardClassifier(root)
    
    # Configure style
    style = ttk.Style()
    style.configure("TButton", padding=5)
    style.configure("TFrame", padding=5)
    
    # Make the window appear centered
    window_width = 1200
    window_height = 800
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    center_x = int(screen_width/2 - window_width/2)
    center_y = int(screen_height/2 - window_height/2)
    root.geometry(f'{window_width}x{window_height}+{center_x}+{center_y}')
    
    # Start the main loop
    root.mainloop()

if __name__ == "__main__":
    main()