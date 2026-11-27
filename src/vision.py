import cv2
import json
import os
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from ultralytics import YOLO
from google import genai
from google.genai import types

# Only keep COCO classes that represent physical retail/grocery items
ALLOWED_RETAIL_CLASSES = {
    "apple", "banana", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "sandwich", "bottle", "wine glass", "cup", "bowl", "book"
}

@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")

class VisualAuditResult(BaseModel):
    detected_items: list[str] = Field(description="List of physical grocery items visible.")
    visual_qty: int = Field(description="Total count of physical grocery items visible.")
    confidence: float = Field(description="Confidence score 0.0 to 1.0.")

def _draw_clean_boxes(frame_bgr, yolo_results):
    """Draws only allowed retail item bounding boxes, ignoring scanner hardware & hands."""
    clean_frame = frame_bgr.copy()
    boxes = yolo_results.boxes
    names_map = yolo_results.names
    kept_items = []
    kept_confs = []

    if boxes is not None and len(boxes) > 0:
        for xyxy, cls_id, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            label = names_map[int(cls_id)]
            conf_val = float(conf)

            # Skip hardware/person classes and low-confidence noise
            if label not in ALLOWED_RETAIL_CLASSES or conf_val < 0.40:
                continue

            # Rename COCO 'book' to 'packaged_box' for cleaner retail UI display
            display_label = "packaged_box" if label == "book" else label
            kept_items.append(display_label)
            kept_confs.append(conf_val)

            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 220, 110)  # Crisp emerald green in BGR
            cv2.rectangle(clean_frame, (x1, y1), (x2, y2), color, 2)

            tag = f"{display_label} {conf_val:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(clean_frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(clean_frame, tag, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    annotated_rgb = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)
    return annotated_rgb, kept_items, kept_confs

def _local_yolo_fallback(kept_items, kept_confs) -> dict:
    avg_conf = round(sum(kept_confs) / len(kept_confs), 2) if kept_confs else 0.75
    return {
        "detected_items": kept_items if kept_items else ["unrecognized_item"],
        "visual_qty": max(1, len(kept_items)),
        "confidence": avg_conf,
        "engine": "YOLOv8n Local Edge Fallback (Offline)",
    }

@st.cache_data(show_spinner=False)
def analyze_checkout_clip(video_path: str):
    yolo_model = load_yolo()

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(total_frames * 0.7)))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Failed to read video frame from {video_path}")

    h, w = frame.shape[:2]
    frame_small = cv2.resize(frame, (512, int(h * (512 / w))))

    yolo_results = yolo_model(frame_small, verbose=False)[0]
    annotated_rgb, kept_items, kept_confs = _draw_clean_boxes(frame_small, yolo_results)

    if os.environ.get("GEMINI_API_KEY"):
        client = genai.Client(http_options={"timeout": 12000})
        pil_img = Image.fromarray(cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB))
        prompt = (
            "You are a self-checkout vision sensor. Examine ONLY physical items clearly visible in this frame. "
            "Do NOT guess unseen items. Identify each physical product name and count total units."
        )

        for model_id in ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]:
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=[pil_img, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=VisualAuditResult,
                        temperature=0.1,
                    ),
                )
                result = json.loads(response.text)
                result["engine"] = f"Hybrid YOLOv8n + {model_id}"
                return result, annotated_rgb
            except Exception:
                continue

    return _local_yolo_fallback(kept_items, kept_confs), annotated_rgb
