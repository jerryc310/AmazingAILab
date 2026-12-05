import json
import re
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

    saliency_map = cv2.GaussianBlur(saliency_map, (31, 31), 0)
    s_min, s_max = float(saliency_map.min()), float(saliency_map.max())
    if s_max > s_min:
        saliency_map = (saliency_map - s_min) / (s_max - s_min)
    else:
        saliency_map = np.zeros_like(saliency_map, dtype=np.float32)

    return saliency_map.astype(np.float32)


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


def _parse_rgb(color_str: str) -> tuple[int, int, int, float]:
    nums = [float(x) for x in re.findall(r"[\d.]+", color_str or "")]
    if len(nums) >= 4:
        return int(nums[0]), int(nums[1]), int(nums[2]), nums[3]
    if len(nums) == 3:
        return int(nums[0]), int(nums[1]), int(nums[2]), 1.0
    return 255, 255, 255, 1.0


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _inspect_dom(
    page,
    target_ids: list[str],
    distractor_ids: list[str],
    required_tokens: list[str],
    required_classes: list[str],
) -> dict:
    """Extracts layout boxes, computed styles, accessibility, and token/class usage."""
    return page.evaluate(
        """({ targetIds, distractorIds, requiredTokens, requiredClasses }) => {
          function getEffectiveBg(el) {
            let cur = el;
            while (cur) {
              const bg = getComputedStyle(cur).backgroundColor;
              if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') {
                return bg;
              }
              cur = cur.parentElement;
            }
            return 'rgb(255, 255, 255)';
          }

          function inspectIds(ids) {
            const out = {};
            for (const id of ids) {
              const el = document.getElementById(id);
              if (!el) continue;
              const rect = el.getBoundingClientRect();
              const cs = getComputedStyle(el);
              const cx = Math.min(window.innerWidth - 1, Math.max(0, rect.left + rect.width / 2));
              const cy = Math.min(window.innerHeight - 1, Math.max(0, rect.top + rect.height / 2));
              const topEl = document.elementFromPoint(cx, cy);
              const isOccluded = topEl ? (!el.contains(topEl) && !topEl.contains(el)) : true;
              const isInteractive = ['BUTTON', 'A', 'INPUT', 'SELECT'].includes(el.tagName) || el.hasAttribute('tabindex');
              out[id] = {
                tag: el.tagName,
                box: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
                fontSize: parseFloat(cs.fontSize) || 14,
                fontWeight: parseInt(cs.fontWeight, 10) || 400,
                color: cs.color,
                bgColor: getEffectiveBg(el),
                cursor: cs.cursor,
                borderRadius: cs.borderRadius,
                isOccluded,
                isInteractive
              };
            }
            return out;
          }

          const rootStyles = getComputedStyle(document.documentElement);
          const tokenValues = {};
          for (const tok of requiredTokens) {
            const val = rootStyles.getPropertyValue(tok).trim();
            if (val) tokenValues[tok] = val;
          }

          const classCounts = {};
          for (const cls of requiredClasses) {
            classCounts[cls] = document.querySelectorAll('.' + cls).length;
          }

          const allEls = Array.from(document.querySelectorAll('body *')).slice(0, 250);
          const fontFamilies = new Set();
          const borderRadii = new Set();
          const renderedBgColors = new Set();
          const bodyFontSize = parseFloat(getComputedStyle(document.body).fontSize) || 16;

          for (const el of allEls) {
            const cs = getComputedStyle(el);
            if (cs.fontFamily) fontFamilies.add(cs.fontFamily.split(',')[0].trim().replace(/['"]/g, ''));
            if (cs.borderRadius && cs.borderRadius !== '0px') borderRadii.add(cs.borderRadius);
            if (cs.backgroundColor && cs.backgroundColor !== 'rgba(0, 0, 0, 0)' && cs.backgroundColor !== 'transparent') {
              renderedBgColors.add(cs.backgroundColor);
            }
          }
          renderedBgColors.add(getEffectiveBg(document.body));

          return {
            targets: inspectIds(targetIds),
            distractors: inspectIds(distractorIds),
            bodyFontSize,
            tokenValues,
            classCounts,
            uniqueFonts: Array.from(fontFamilies),
            uniqueRadii: Array.from(borderRadii),
            renderedBgColors: Array.from(renderedBgColors),
            hasHorizontalOverflow: document.documentElement.scrollWidth > window.innerWidth + 2,
            rawHtml: document.documentElement.outerHTML
          };
        }""",
        {
            "targetIds": target_ids,
            "distractorIds": distractor_ids,
            "requiredTokens": required_tokens,
            "requiredClasses": required_classes,
        },
    )


def _save_critique_overlay(
    screenshot_path: str,
    saliency_map: np.ndarray,
    target_boxes: dict[str, dict],
    distractor_boxes: dict[str, dict],
    findings: list[dict],
    out_path: str,
) -> None:
    img = cv2.imread(screenshot_path)
    heatmap_uint8 = (saliency_map * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.65, heatmap_color, 0.35, 0)

    for eid, box in target_boxes.items():
        x1, y1 = int(box["x"]), int(box["y"])
        x2, y2 = int(box["x"] + box["width"]), int(box["y"] + box["height"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 210, 0), 3)
        cv2.putText(overlay, f"TARGET #{eid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 210, 0), 2)

    for eid, box in distractor_boxes.items():
        x1, y1 = int(box["x"]), int(box["y"])
        x2, y2 = int(box["x"] + box["width"]), int(box["y"] + box["height"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 230), 2)
        cv2.putText(overlay, f"DISTRACTOR #{eid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230), 1)

    y_cursor = 26
    for f in findings[:4]:
        label = f"[{f['pillar']} | {f['severity'].upper()}] {f['issue']}"
        box_w = min(overlay.shape[1] - 10, 18 + len(label) * 8)
        cv2.rectangle(overlay, (10, y_cursor - 16), (box_w, y_cursor + 6), (15, 23, 42), -1)
        cv2.putText(overlay, label, (14, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
        y_cursor += 26

    cv2.imwrite(out_path, overlay)


def grade_submission(task_path: str, html_path: str, out_dir: str | None = None) -> dict:
    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    viewport = task.get("viewport", {"width": 1280, "height": 800})
    w, h = int(viewport["width"]), int(viewport["height"])

    target_ids = task.get("target_ids", [])
    distractor_ids = task.get("distractor_ids", [])
    required_tokens = task.get("required_tokens", [])
    required_classes = task.get("required_classes", [])
    allowed_palette = [c.upper() for c in task.get("allowed_palette_hex", [])]
    banned_patterns = [p.lower() for p in task.get("banned_patterns", [])]
    min_cta_height = float(task.get("min_cta_height_px", 40))
    min_body_font = float(task.get("min_body_font_px", 12))

    output_folder = Path(out_dir) if out_dir else Path(html_path).parent
    output_folder.mkdir(parents=True, exist_ok=True)
    render_path = str(output_folder / "render.png")
    overlay_path = str(output_folder / "critique_overlay.png")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": w, "height": h})
        page.goto(Path(html_path).resolve().as_uri(), wait_until="networkidle")
        page.wait_for_timeout(300)
        page.screenshot(path=render_path, full_page=False)
        dom = _inspect_dom(page, target_ids, distractor_ids, required_tokens, required_classes)
        browser.close()

    targets = dom["targets"]
    distractors = dom["distractors"]
    critical_failures = []
    findings = []

    missing = [tid for tid in target_ids if tid not in targets or targets[tid]["box"]["width"] <= 0]
    if missing:
        return {
            "score": 0.0,
            "pillar_scores": {"Utility": 0.0, "Consistency": 0.0, "Craft": 0.0},
            "critical_failures": [f"Missing or zero-size target IDs: {missing}"],
            "findings": [],
        }

    target_boxes = {k: v["box"] for k, v in targets.items()}
    distractor_boxes = {k: v["box"] for k, v in distractors.items()}
    target_mask = _boxes_to_mask(target_boxes, w, h)
    distractor_mask = _boxes_to_mask(distractor_boxes, w, h)

    target_area_ratio = float(target_mask.sum()) / float(h * w)
    if target_area_ratio > 0.28:
        return {
            "score": 0.0,
            "pillar_scores": {"Utility": 0.0, "Consistency": 0.0, "Craft": 0.0},
            "critical_failures": [f"Anti-gaming failure: targets cover {target_area_ratio:.1%} of viewport (>28%)."],
            "findings": [],
        }

    saliency_map = compute_saliency_map(render_path)
    threshold = float(np.quantile(saliency_map, 0.85))
    hotspots = (saliency_map >= threshold).astype(np.uint8)
    total_hotspot_pixels = max(1, int(hotspots.sum()))

    target_gaze_share = float((hotspots & target_mask).sum()) / total_hotspot_pixels
    distractor_gaze_share = float((hotspots & distractor_mask).sum()) / total_hotspot_pixels

    # =========================================================================
    # PILLAR 1: UTILITY (Hierarchy, Accessibility, Interaction, Persona Fit)
    # =========================================================================
    # 1a. Perceptual gaze hierarchy (45 pts)
    gaze_pts = min(45.0, (target_gaze_share / 0.24) * 45.0)
    distractor_penalty = min(25.0, (distractor_gaze_share / 0.15) * 25.0)
    if target_gaze_share < 0.12:
        findings.append({"pillar": "Utility", "severity": "high", "issue": f"Low target gaze share ({target_gaze_share:.1%})"})
    if distractor_gaze_share > 0.15:
        findings.append({"pillar": "Utility", "severity": "high", "issue": f"Distractor hijacked {distractor_gaze_share:.1%} of gaze"})

    # 1b. Accessibility contrast & semantic interactivity (30 pts)
    contrasts = []
    a11y_penalty = 0.0
    for tid, info in targets.items():
        fg = _parse_rgb(info["color"])[:3]
        bg = _parse_rgb(info["bgColor"])[:3]
        ratio = _contrast_ratio(fg, bg)
        contrasts.append(ratio)
        if ratio < 3.0:
            critical_failures.append(f"WCAG contrast failure on #{tid}: {ratio:.2f}:1 (<3.0:1)")
            a11y_penalty += 20.0
            findings.append({"pillar": "Utility", "severity": "blocker", "issue": f"#{tid} unreadable contrast ({ratio:.1f}:1)"})
        elif ratio < 4.5:
            a11y_penalty += 10.0
            findings.append({"pillar": "Utility", "severity": "medium", "issue": f"#{tid} below AA contrast ({ratio:.1f}:1)"})

        if ("btn" in tid or "cta" in tid) and not info["isInteractive"]:
            a11y_penalty += 10.0
            findings.append({"pillar": "Utility", "severity": "high", "issue": f"#{tid} uses non-interactive <{info['tag'].lower()}>"})

    min_contrast = min(contrasts) if contrasts else 1.0
    a11y_pts = max(0.0, 30.0 - a11y_penalty)

    # 1c. Persona & interaction constraints: target size, body font, above-fold, occlusion (25 pts)
    interaction_pts = 25.0
    above_fold_rate = sum(1 for b in target_boxes.values() if b["y"] >= 0 and (b["y"] + b["height"]) <= h) / len(target_ids)
    if above_fold_rate < 1.0:
        interaction_pts -= 12.0
        findings.append({"pillar": "Utility", "severity": "high", "issue": "Primary target pushed below fold"})

    for tid, info in targets.items():
        if info["isOccluded"]:
            critical_failures.append(f"Target #{tid} is occluded by another element.")
            interaction_pts -= 20.0
            findings.append({"pillar": "Utility", "severity": "blocker", "issue": f"#{tid} occluded"})
        if ("btn" in tid or "cta" in tid) and info["box"]["height"] < min_cta_height:
            interaction_pts -= 8.0
            findings.append({"pillar": "Utility", "severity": "medium", "issue": f"#{tid} height {info['box']['height']:.0f}px < {min_cta_height:.0f}px"})

    if dom["bodyFontSize"] < min_body_font:
        interaction_pts -= 8.0
        findings.append({"pillar": "Utility", "severity": "medium", "issue": f"Body font {dom['bodyFontSize']:.0f}px < {min_body_font:.0f}px"})
    if dom["hasHorizontalOverflow"]:
        interaction_pts -= 10.0
        findings.append({"pillar": "Utility", "severity": "high", "issue": "Horizontal page overflow detected"})

    utility_score = round(max(0.0, min(100.0, gaze_pts + a11y_pts + max(0.0, interaction_pts) - distractor_penalty)), 2)

    # =========================================================================
    # PILLAR 2: CONSISTENCY (Tokens, Class Reuse, Component Uniformity)
    # =========================================================================
    html_lower = dom["rawHtml"].lower()
    consistency_score = 100.0

    # 2a. Required CSS custom property definitions & var(--token) usage
    if required_tokens:
        defined_count = sum(1 for tok in required_tokens if tok in dom["tokenValues"])
        used_count = sum(1 for tok in required_tokens if f"var({tok.lower()})" in html_lower)
        token_ratio = (defined_count + used_count) / (2.0 * len(required_tokens))
        token_penalty = (1.0 - token_ratio) * 50.0
        consistency_score -= token_penalty
        if token_ratio < 1.0:
            findings.append({
                "pillar": "Consistency",
                "severity": "high",
                "issue": f"Design token adherence {defined_count}/{len(required_tokens)} defined, {used_count}/{len(required_tokens)} referenced",
            })

    # 2b. Required component class reuse
    if required_classes:
        reused_count = sum(1 for cls in required_classes if dom["classCounts"].get(cls, 0) > 0)
        class_ratio = reused_count / len(required_classes)
        consistency_score -= (1.0 - class_ratio) * 35.0
        if class_ratio < 1.0:
            missing_cls = [c for c in required_classes if dom["classCounts"].get(c, 0) == 0]
            findings.append({"pillar": "Consistency", "severity": "high", "issue": f"Missing required component classes: {missing_cls}"})

    # 2c. System discipline: penalize fragmented font families & rogue radii
    if len(dom["uniqueFonts"]) > 2:
        consistency_score -= (len(dom["uniqueFonts"]) - 2) * 10.0
        findings.append({"pillar": "Consistency", "severity": "low", "issue": f"Too many font families ({len(dom['uniqueFonts'])})"})
    if len(dom["uniqueRadii"]) > 3:
        consistency_score -= (len(dom["uniqueRadii"]) - 3) * 8.0
        findings.append({"pillar": "Consistency", "severity": "low", "issue": f"Fragmented border radii ({len(dom['uniqueRadii'])} variants)"})

    consistency_score = round(max(0.0, min(100.0, consistency_score)), 2)

    # =========================================================================
    # PILLAR 3: CRAFT (Anti-Slop Restraint, Palette Discipline, Scale, Rhythm)
    # =========================================================================
    craft_score = 100.0

    # 3a. Banned AI-slop / generic trope patterns
    banned_hits = [pat for pat in banned_patterns if pat in html_lower]
    if banned_hits:
        craft_score -= min(50.0, len(banned_hits) * 20.0)
        findings.append({"pillar": "Craft", "severity": "high", "issue": f"Generic/banned styling patterns found: {banned_hits[:3]}"})

    # 3b. Allowed palette discipline (when brand kit specifies exact hexes)
    if allowed_palette:
        rendered_hexes = {_rgb_to_hex(_parse_rgb(c)[:3]) for c in dom["renderedBgColors"]}
        off_palette = [hx for hx in rendered_hexes if hx not in allowed_palette]
        if off_palette:
            craft_score -= min(30.0, len(off_palette) * 10.0)
            findings.append({"pillar": "Craft", "severity": "medium", "issue": f"Off-palette background colors used: {off_palette[:3]}"})

    # 3c. Intentional typographic scale (headline/primary target >= 1.35x body copy)
    max_target_font = max(t["fontSize"] for t in targets.values())
    scale_ratio = max_target_font / max(1.0, dom["bodyFontSize"])
    if scale_ratio < 1.35:
        craft_score -= 20.0
        findings.append({"pillar": "Craft", "severity": "medium", "issue": f"Weak typographic scale ({scale_ratio:.2f}x body size)"})

    # 3d. Compositional restraint (penalize fragmented visual noise)
    num_components, _ = cv2.connectedComponents(hotspots)
    if num_components > 7:
        craft_score -= min(25.0, (num_components - 7) * 5.0)
        findings.append({"pillar": "Craft", "severity": "medium", "issue": f"Visual clutter ({num_components} competing saliency clusters)"})

    craft_score = round(max(0.0, min(100.0, craft_score)), 2)

    # =========================================================================
    # EQUAL-WEIGHT OVERALL SCORE & CRITICAL FAILURE GATE
    # =========================================================================
    overall_score = round((utility_score + consistency_score + craft_score) / 3.0, 2)
    if critical_failures:
        overall_score = min(overall_score, 50.0)

    _save_critique_overlay(render_path, saliency_map, target_boxes, distractor_boxes, findings, overlay_path)

    return {
        "score": overall_score,
        "pillar_scores": {
            "Utility": utility_score,
            "Consistency": consistency_score,
            "Craft": craft_score,
        },
        "critical_failures": critical_failures,
        "findings": findings,
        "metrics": {
            "target_gaze_share": round(target_gaze_share, 4),
            "distractor_gaze_share": round(distractor_gaze_share, 4),
            "min_target_contrast": round(min_contrast, 2),
            "typographic_scale_ratio": round(scale_ratio, 2),
            "above_fold_rate": round(above_fold_rate, 4),
        },
        "render_path": render_path,
        "overlay_path": overlay_path,
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python grade.py <task.json> <submission.html>")
        sys.exit(1)
    result = grade_submission(sys.argv[1], sys.argv[2])
    print(json.dumps(result, indent=2))
