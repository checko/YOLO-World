#!/usr/bin/env python3
"""
YOLO-World Gradio Demo using Ultralytics
This version avoids the mmcv dependency issues and works on NVIDIA GB10 Blackwell.
"""

import gradio as gr
from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
import torch

# Initialize models (lazily loaded)
models = {}
last_classes = {}

def get_model(model_size: str = "yolov8l-worldv2"):
    """Get or load a YOLO-World model."""
    if model_size not in models:
        # Load model on CPU first to avoid CLIP tokenizer CUDA issues
        model = YOLO(f"{model_size}.pt")
        models[model_size] = model
    return models[model_size]


def run_detection(image: Image.Image, classes: str, confidence: float, model_size: str):
    """Run YOLO-World detection on an image."""
    if image is None:
        return None
    
    # Parse classes
    class_list = [c.strip() for c in classes.split(",") if c.strip()]
    if not class_list:
        class_list = ["person", "car", "dog", "cat"]
    
    # Get model
    model = get_model(model_size)
    
    # Only update classes if they changed (avoid repeated CLIP calls)
    class_key = (model_size, tuple(class_list))
    if class_key not in last_classes:
        # Set classes on CPU to avoid CLIP tokenizer CUDA issue
        model.to("cpu")
        model.set_classes(class_list)
        last_classes[class_key] = True
    
    # Move to GPU for inference
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Run inference
    results = model.predict(
        source=image,
        conf=confidence,
        device=device,
        verbose=False
    )
    
    # Get annotated image
    if results and len(results) > 0:
        annotated = results[0].plot()
        return Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    
    return image


# Build Gradio interface
with gr.Blocks(title="YOLO-World Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🌍 YOLO-World: Real-Time Open-Vocabulary Object Detection
    
    Upload an image and enter custom classes to detect. YOLO-World can detect **any object** based on text descriptions!
    
    Running on **NVIDIA GB10** (Blackwell Architecture)
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Input Image")
            classes_input = gr.Textbox(
                label="Classes to Detect",
                value="person, car, bicycle, traffic light, dog, cat, bus, truck",
                placeholder="Enter comma-separated class names...",
                lines=3
            )
            
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    choices=["yolov8s-worldv2", "yolov8m-worldv2", "yolov8l-worldv2", "yolov8x-worldv2"],
                    value="yolov8l-worldv2",
                    label="Model Size"
                )
                confidence_slider = gr.Slider(
                    minimum=0.01,
                    maximum=1.0,
                    value=0.25,
                    step=0.01,
                    label="Confidence Threshold"
                )
            
            detect_btn = gr.Button("🔍 Detect Objects", variant="primary", size="lg")
            clear_btn = gr.Button("🗑️ Clear", size="sm")
        
        with gr.Column(scale=1):
            image_output = gr.Image(type="pil", label="Detection Results")
    
    # Example images
    gr.Examples(
        examples=[
            ["demo/sample_images/bus.jpg", "person, bus, car", 0.25, "yolov8l-worldv2"],
        ],
        inputs=[image_input, classes_input, confidence_slider, model_dropdown],
        outputs=image_output,
        fn=run_detection,
        cache_examples=False
    )
    
    # Connect handlers
    detect_btn.click(
        fn=run_detection,
        inputs=[image_input, classes_input, confidence_slider, model_dropdown],
        outputs=image_output
    )
    
    clear_btn.click(
        fn=lambda: (None, None),
        inputs=None,
        outputs=[image_input, image_output]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=8070,
        share=False
    )
