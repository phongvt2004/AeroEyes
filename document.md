This revised technical document focuses strictly on the **Training, Inference, and Testing** phases. It details how to leverage the 14 video pairs to create a working model and immediately visualize the results on a test video or public stream, keeping strictly within the 50M parameter limit.

---

# Comprehensive Technical Strategy: Few-Shot Object Detection

## 1. System Architecture: YOLOv8-Small
To adhere to the **50M parameter limit** while maximizing few-shot performance, **YOLOv8-Small** is the optimal choice. It balances feature depth with model size, allowing for effective transfer learning on small datasets.

*   **Model Selected:** YOLOv8-Small (`yolov8s.pt`)
*   **Parameter Count:** **11.2 Million** (Utilization: ~22% of 50M limit).
*   **Architecture Type:** Anchor-free, CSPDarknet backbone.
*   **Why this fits:** The remaining parameter budget allows for heavy over-parameterization in the detection head if needed, though the standard architecture is sufficient. Its pre-trained weights (COCO) provide the spatial understanding required to learn new objects from just 14 videos.

---

## 2. Data Strategy: Maximizing 14 Videos

With only 14 object-video pairs, simple random splitting will cause data leakage (the model will "memorize" the background rather than the object). You must use a **Video-Level Split**.

### A. Dataset Partitioning
*   **Training Set:** 12 Videos.
*   **Validation Set:** 1 Video (for hyperparameter tuning).
*   **Test Set:** 1 Video (Held out completely for the final inference test).

### B. Frame Extraction & Annotation
Don't annotate every frame. Over-correlation hurts training.
1.  **Extract:** 1 frame every 0.5 to 1.0 seconds.
2.  **Yield:** Approx. 30-50 frames per video.
3.  **Total Dataset:** ~400–600 annotated images.
4.  **Annotation Format:** YOLO TXT format (class_id, x_center, y_center, width, height).

### C. Few-Shot Augmentation (MPAD)
We apply aggressive augmentation during the data loading phase to simulate thousands of variations.

*   **Mosaic:** Enabled (Mixes 4 training images into 1).
*   **MixUp:** 0.15 (Overlays images to reduce overfitting).
*   **Scale:** 0.5 (Simulates the object being closer/further).
*   **Degrees:** +/- 10° (Simulates camera rotation).

---

## 3. Training Implementation (The "Freeze" Strategy)

We use a **Transfer Learning** approach where we freeze the backbone (the part of the brain that understands shapes/lines) and only retrain the head (the part that identifies *your* specific object). This prevents the model from destroying pre-learned features given the small dataset.

**Python Implementation Script:**

```python
from ultralytics import YOLO

def train_few_shot():
    # 1. Load the lightweight pre-trained model (11.2M params)
    model = YOLO('yolov8s.pt')

    # 2. Train with strict constraints for small data
    results = model.train(
        data='dataset.yaml',    # Path to your data config
        epochs=100,             # High epochs needed for convergence
        imgsz=640,
        batch=8,                # Keep batch small for regularization
        
        # CRITICAL: Freeze the backbone layers
        # YOLOv8s has 22 layers; freezing 10 keeps the feature extractor static
        freeze=10,              
        
        # Hyperparameters optimized for small datasets
        lr0=0.001,              # Lower learning rate
        weight_decay=0.0005,    # Strong L2 regularization
        dropout=0.2,            # 20% Dropout
        patience=20,            # Stop if no improvement for 20 epochs
        
        project='few_shot_project',
        name='run_14videos'
    )

if __name__ == '__main__':
    train_few_shot()
```

---

## 4. Inference & Visualization (Public/Local Test)

Once training is complete, you need to verify performance. Since you requested a "Public Test" or "Video Inference," here are the two specific methods to execute this.

### Method A: Inference on Local Video (The "Held-Out" Video)
This runs the model on the 14th video you kept separate during data prep. It generates a new video file with bounding boxes drawn.

```python
from ultralytics import YOLO
import cv2

# Load your fine-tuned custom model
model = YOLO('few_shot_project/run_14videos/weights/best.pt')

# Run inference on the held-out video file
# save=True: Writes the output video to disk
# conf=0.25: Confidence threshold (adjust lower if detections are missed)
results = model.predict(
    source='path/to/held_out_video_14.mp4', 
    save=True, 
    conf=0.25, 
    iou=0.5,
    imgsz=640
)

print("Inference complete. Video saved to runs/detect/predict/")
```

### Method B: Public Test (YouTube Inference)
If you want to test the model on a public dataset or a YouTube video to simulate a "real-world" blind test, YOLOv8 supports direct URL streaming.

```python
from ultralytics import YOLO

# Load model
model = YOLO('few_shot_project/run_14videos/weights/best.pt')

# Run inference directly on a YouTube URL
# show=True: Opens a window and plays the video with detections live
results = model.predict(
    source='https://www.youtube.com/watch?v=YOUR_TEST_VIDEO_ID',
    show=True,   # Live visualization
    save=True,   # Save the result
    conf=0.25
)
```

---

## 5. Analyzing the Results

After running the inference script, you will check the output video. In a strict 14-video scenario, look for specific failure modes:

1.  **Flickering:** The box appears and disappears rapidly.
    *   *Fix:* Lower `conf` threshold to 0.15 during inference.
2.  **Drift:** The box slowly moves away from the object.
    *   *Fix:* The object might be rotating in a way not seen in training. Re-run training with higher `degrees` augmentation.
3.  **False Positives:** Background is detected as the object.
    *   *Fix:* Increase `conf` threshold or add "background images" (images with *no* objects) to the training set.

## 6. Summary Checklist

| Step | Action |
| :--- | :--- |
| **1** | **Select Model:** Download `yolov8s.pt`. |
| **2** | **Split Data:** Set aside Video #14 for the final test. |
| **3** | **Annotate:** Label frames from Videos 1-13. |
| **4** | **Train:** Run the Python training script with `freeze=10`. |
| **5** | **Verify:** Check `best.pt` was created in the `weights` folder. |
| **6** | **Test:** Run the "Method A" script on Video #14. |
| **7** | **Result:** Open the saved `.mp4` file to validate detection quality. |