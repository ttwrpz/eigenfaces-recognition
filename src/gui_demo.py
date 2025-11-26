"""
GUI Demo Application for Face Recognition

This module provides an interactive GUI for demonstrating the eigenfaces system.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
from typing import Optional
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from preprocessing import FacePreprocessor, ORLDatasetLoader
from recognition import FaceRecognitionSystem
from visualization import EigenfaceVisualizer


class EigenfaceGUI:
    """GUI application for eigenfaces face recognition."""

    def __init__(self, root: tk.Tk):
        """
        Initialize GUI application.

        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Eigenfaces Face Recognition System")
        self.root.geometry("1200x800")

        # Initialize components
        self.preprocessor = FacePreprocessor()
        self.recognition_system = None
        self.visualizer = EigenfaceVisualizer()

        # Data storage
        self.current_image = None
        self.current_image_path = None

        # Create GUI
        self.create_widgets()

    def create_widgets(self):
        """Create GUI widgets."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)

        # Title
        title_label = ttk.Label(
            main_frame,
            text="Eigenfaces Face Recognition System",
            font=("Arial", 18, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=10)

        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)

        # Training section
        ttk.Label(control_frame, text="Training", font=("Arial", 12, "bold")).grid(
            row=0, column=0, columnspan=2, pady=5
        )

        ttk.Button(
            control_frame, text="Load Dataset", command=self.load_dataset
        ).grid(row=1, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        ttk.Label(control_frame, text="Components:").grid(row=2, column=0, sticky=tk.W)
        self.n_components_var = tk.IntVar(value=50)
        ttk.Spinbox(
            control_frame, from_=1, to=200, textvariable=self.n_components_var,
            width=10
        ).grid(row=2, column=1, sticky=tk.W)

        ttk.Button(
            control_frame, text="Train Model", command=self.train_model
        ).grid(row=3, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        # Separator
        ttk.Separator(control_frame, orient=tk.HORIZONTAL).grid(
            row=4, column=0, columnspan=2, pady=10, sticky=(tk.W, tk.E)
        )

        # Recognition section
        ttk.Label(control_frame, text="Recognition", font=("Arial", 12, "bold")).grid(
            row=5, column=0, columnspan=2, pady=5
        )

        ttk.Button(
            control_frame, text="Load Image", command=self.load_image
        ).grid(row=6, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        ttk.Button(
            control_frame, text="Recognize Face", command=self.recognize_face
        ).grid(row=7, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        # Separator
        ttk.Separator(control_frame, orient=tk.HORIZONTAL).grid(
            row=8, column=0, columnspan=2, pady=10, sticky=(tk.W, tk.E)
        )

        # Visualization section
        ttk.Label(control_frame, text="Visualization", font=("Arial", 12, "bold")).grid(
            row=9, column=0, columnspan=2, pady=5
        )

        ttk.Button(
            control_frame, text="Show Eigenfaces", command=self.show_eigenfaces
        ).grid(row=10, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        ttk.Button(
            control_frame, text="Show Mean Face", command=self.show_mean_face
        ).grid(row=11, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        ttk.Button(
            control_frame, text="Variance Plot", command=self.show_variance
        ).grid(row=12, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

        # Status section
        ttk.Label(control_frame, text="Status", font=("Arial", 12, "bold")).grid(
            row=13, column=0, columnspan=2, pady=5
        )

        self.status_text = tk.Text(control_frame, height=10, width=30)
        self.status_text.grid(row=14, column=0, columnspan=2, pady=5)

        # Center panel - Image display
        image_frame = ttk.LabelFrame(main_frame, text="Image", padding="10")
        image_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)

        self.image_label = ttk.Label(image_frame, text="No image loaded")
        self.image_label.pack(expand=True, fill=tk.BOTH)

        # Right panel - Results
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=1, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)

        self.results_text = tk.Text(results_frame, height=20, width=40)
        self.results_text.pack(expand=True, fill=tk.BOTH)

        # Initial status
        self.log_status("Ready. Please load dataset and train model.")

    def log_status(self, message: str):
        """Add message to status log."""
        self.status_text.insert(tk.END, f"{message}\n")
        self.status_text.see(tk.END)
        self.root.update()

    def load_dataset(self):
        """Load ORL dataset."""
        data_path = filedialog.askdirectory(title="Select ORL Dataset Directory")

        if not data_path:
            return

        try:
            self.log_status(f"Loading dataset from {data_path}...")

            loader = ORLDatasetLoader(data_path)
            self.images, self.labels, self.image_paths = loader.load_dataset()

            self.log_status(f"Loaded {len(self.images)} images")
            self.log_status(f"Number of subjects: {len(np.unique(self.labels))}")

            messagebox.showinfo("Success", f"Loaded {len(self.images)} images successfully!")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to load dataset:\n{str(e)}")

    def train_model(self):
        """Train eigenfaces model."""
        if not hasattr(self, 'images'):
            messagebox.showerror("Error", "Please load dataset first!")
            return

        try:
            n_components = self.n_components_var.get()
            self.log_status(f"Training model with {n_components} components...")

            # Create and train recognition system
            self.recognition_system = FaceRecognitionSystem(
                n_components=n_components,
                k_neighbors=1
            )

            # Use 80% for training
            n_train = int(len(self.images) * 0.8)
            indices = np.random.permutation(len(self.images))
            train_indices = indices[:n_train]

            x_train = self.images[train_indices]
            y_train = self.labels[train_indices]

            self.recognition_system.train(x_train, y_train)

            # Get model info
            info = self.recognition_system.get_model_info()

            self.log_status("Training completed!")
            self.log_status(f"Variance explained: {info['variance_explained']:.2%}")
            self.log_status(f"Threshold: {info['distance_threshold']:.4f}")

            messagebox.showinfo("Success", "Model trained successfully!")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to train model:\n{str(e)}")

    def load_image(self):
        """Load image for recognition."""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.pgm *.jpg *.jpeg *.png"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        try:
            # Load and preprocess
            img = self.preprocessor.load_image(file_path)
            self.current_image = self.preprocessor.flatten_image(img)
            self.current_image_path = file_path

            # Display image
            img_pil = Image.open(file_path).convert('L')
            img_pil = img_pil.resize((300, 300), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img_pil)

            self.image_label.configure(image=img_tk, text="")
            self.image_label.image = img_tk  # Keep reference

            self.log_status(f"Loaded image: {os.path.basename(file_path)}")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to load image:\n{str(e)}")

    def recognize_face(self):
        """Recognize loaded face."""
        if self.recognition_system is None:
            messagebox.showerror("Error", "Please train model first!")
            return

        if self.current_image is None:
            messagebox.showerror("Error", "Please load an image first!")
            return

        try:
            self.log_status("Recognizing face...")

            label, name, distance, confidence = self.recognition_system.recognize_single(
                self.current_image
            )

            # Display results
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "=" * 40 + "\n")
            self.results_text.insert(tk.END, "RECOGNITION RESULT\n")
            self.results_text.insert(tk.END, "=" * 40 + "\n\n")
            self.results_text.insert(tk.END, f"Predicted: {name}\n")
            self.results_text.insert(tk.END, f"Label: {label}\n")
            self.results_text.insert(tk.END, f"Confidence: {confidence:.2%}\n")
            self.results_text.insert(tk.END, f"Distance: {distance:.4f}\n")
            self.results_text.insert(tk.END, f"Threshold: {self.recognition_system.distance_threshold:.4f}\n")

            if label == -1:
                self.results_text.insert(tk.END, "\nStatus: UNKNOWN FACE\n")
            else:
                self.results_text.insert(tk.END, "\nStatus: RECOGNIZED\n")

            self.log_status(f"Result: {name} (confidence: {confidence:.2%})")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Recognition failed:\n{str(e)}")

    def show_eigenfaces(self):
        """Display eigenfaces."""
        if self.recognition_system is None:
            messagebox.showerror("Error", "Please train model first!")
            return

        try:
            eigenfaces = self.recognition_system.model.eigenfaces

            fig = self.visualizer.plot_eigenfaces(eigenfaces, n_display=16)
            plt.show()

            self.log_status("Displaying eigenfaces")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to show eigenfaces:\n{str(e)}")

    def show_mean_face(self):
        """Display mean face."""
        if self.recognition_system is None:
            messagebox.showerror("Error", "Please train model first!")
            return

        try:
            mean_face = self.recognition_system.model.mean_face

            fig = self.visualizer.plot_mean_face(mean_face)
            plt.show()

            self.log_status("Displaying mean face")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to show mean face:\n{str(e)}")

    def show_variance(self):
        """Display variance explained plot."""
        if self.recognition_system is None:
            messagebox.showerror("Error", "Please train model first!")
            return

        try:
            variance_ratios = self.recognition_system.model.get_variance_explained()

            fig = self.visualizer.plot_variance_explained(variance_ratios)
            plt.show()

            self.log_status("Displaying variance plot")

        except Exception as e:
            self.log_status(f"Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to show variance plot:\n{str(e)}")


def main():
    """Run the GUI application."""
    root = tk.Tk()
    app = EigenfaceGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
