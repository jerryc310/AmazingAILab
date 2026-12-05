import json
import sys
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright


def compute_saliency_map(image_path: str) -> np.ndarray:
    """Computes a normalized [0, 1] saliency heatmap using OpenCV Spectral Residual."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read screenshot at {image_path}")

    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    success, saliency_map = saliency.computeSaliency(img)
    if not success:
        raise RuntimeError("OpenCV saliency computation failed.")

    # Smooth to approximate foveal gaze spread and normalize to [0, 1]
    saliency_map = cv2.GaussianBlur(saliency_map, (31, 31), 0)
    s_min, s_max = float(saliency_map.min()), float(saliency_map.max())
    if s_max > s_min:
        saliency_map = (saliency_map - s_min) / (s_max - s_min)
    else:
        saliency_map = np.zeros_like(saliency_map, dtype=np.float32)

    return saliency_map.astype(np.float32)


def _get_element_boxes(page, element_ids: list[str]) -> dict[str, dict]:
    boxes = {}
    for eid in element_ids:
        loc = page.locator(f"#{eid}")
        if loc.count() == 0:
            continue
        box = loc.first.bounding_box()
        if box and box["width"] > 0 and box["height"] > 0:
            boxes[eid] = box
    return boxes


def _boxes_to_mask(boxes: dict[str, dict], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes.values():
        x1 = max(0, int(round(box["x"])))
        y1 = max(0, int(round(box["y"])))
        x2 = min(width, int(round(box["x"] + box["width"])))
        y2 = min(height, int(round(box["y"] + box["height"])))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


def _save_overlay(
    screenshot_path: str,
    saliency_map: np.ndarray,
    target_boxes: dict[str, dict],
    distractor_boxes: dict[str, dict],
    out_path: str,
) -> None:
    img = cv2.imread(screenshot_path)
    heatmap_uint8 = (saliency_map * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.62, heatmap_color, 0.38, 0)

    # Green rectangles for primary targets
    for eid, box in target_boxes.items():
        x1, y1 = int(box["x"]), int(box["y"])
        x2, y2 = int(box["x"] + box["width"]), int(box["y"] + box["height"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 0), 3)
        cv2.putText(overlay, f"TARGET: #{eid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

    # Red rectangles for distractors
    for eid, box in distractor_boxes.items():
        x1, y1 = int(box["x"]), int(box["y"])
        x2, y2 = int(box["x"] + box["width"]), int(box["y"] + box["height"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 230), 2)
        cv2.putText(overlay, f"DISTRACTOR: #{eid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230), 1)

    cv2.imwrite(out_path, overlay)


def grade_submission(task_path: str, html_path: str, out_dir: str | None = None) -> dict:
    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    viewport = task.get("viewport", {"width": 1280, "height": 800})
    w, h = int(viewport["width"]), int(viewport["height"])
    target_ids = task.get("target_ids", [])
    distractor_ids = task.get("distractor_ids", [])

    output_folder = Path(out_dir) if out_dir else Path(html_path).parent
    output_folder.mkdir(parents=True, exist_ok=True)
    render_path = str(output_folder / "render.png")
    overlay_path = str(output_folder / "heatmap_overlay.png")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": w, "height": h})
        page.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
        page.wait_for_timeout(300)
        page.screenshot(path=render_path, full_page=False)

        target_boxes = _get_element_boxes(page, target_ids)
        distractor_boxes = _get_element_boxes(page, distractor_ids)
        browser.close()

    if len(target_boxes) < len(target_ids):
        missing = [tid for tid in target_ids if tid not in target_boxes]
        return {
            "score": 0.0,
            "reason": f"Missing or zero-size required target elements: {missing}",
        }

    target_mask = _boxes_to_mask(target_boxes, w, h)
    distractor_mask = _boxes_to_mask(distractor_boxes, w, h)

    # Anti-gaming check: prevent oversized full-screen buttons from capturing all saliency
    target_area_ratio = float(target_mask.sum()) / float(h * w)
    if target_area_ratio > 0.25:
        return {
            "score": 0.0,
            "reason": f"Anti-gaming failure: target elements cover {target_area_ratio:.1%} of viewport (max 25%).",
        }

    saliency_map = compute_saliency_map(render_path)
    _save_overlay(render_path, saliency_map, target_boxes, distractor_boxes, overlay_path)

    # Top 15% brightest saliency pixels represent initial fixation hotspots
    threshold = float(np.quantile(saliency_map, 0.85))
    hotspots = (saliency_map >= threshold).astype(np.uint8)
    total_hotspot_pixels = max(1, int(hotspots.sum()))

    target_gaze_share = float((hotspots & target_mask).sum()) / total_hotspot_pixels
    distractor_gaze_share = float((hotspots & distractor_mask).sum()) / total_hotspot_pixels

    # Check how many targets sit cleanly above the fold
    above_fold_count = sum(
        1 for b in target_boxes.values() if b["y"] >= 0 and (b["y"] + b["height"]) <= h
    )
    above_fold_rate = above_fold_count / max(1, len(target_ids))

    # Weighted 0-100 score: reward target fixation + visibility, penalize distractor leakage
    gaze_points = min(70.0, (target_gaze_share / 0.25) * 70.0)
    fold_points = above_fold_rate * 30.0
    distractor_penalty = min(30.0, (distractor_gaze_share / 0.15) * 30.0)

    final_score = round(max(0.0, min(100.0, gaze_points + fold_points - distractor_penalty)), 2)

    return {
        "score": final_score,
        "target_gaze_share": round(target_gaze_share, 4),
        "distractor_gaze_share": round(distractor_gaze_share, 4),
        "above_fold_rate": round(above_fold_rate, 4),
        "target_area_ratio": round(target_area_ratio, 4),
        "render_path": render_path,
        "overlay_path": overlay_path,
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python grade.py <task.json> <submission.html>")
        sys.exit(1)
    result = grade_submission(sys.argv[1], sys.argv[2])
    print(json.dumps(result, indent=2))
