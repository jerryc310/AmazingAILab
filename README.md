# AmazingAILab

# EyeMap-Bench: Evaluating Visual Hierarchy & Attention Management in Generative UI

**Team 76 — Design Track | Frontier AI Evals Hackathon**

EyeMap-Bench is a deterministic, code-graded evaluation suite that measures whether AI-generated user interfaces actually guide human visual attention toward task-critical elements (primary CTAs, key metrics, critical alerts) rather than burying them in visual clutter.

---

## 1. Why This Matters: Better Than What Exists

Existing UI/UX benchmarks evaluate surface aesthetics, token adherence, or bug detection, but none measure **perceptual attention allocation**:

| Benchmark | What It Measures | What It Misses |
| :--- | :--- | :--- |
| **UI-Bench / Design Arena** | Blind human aesthetic preference ("which looks nicer?") | Whether users actually notice the primary action or critical warning |
| **open-design-system-bench** | CSS design-token & component compliance | Visual prominence, contrast hierarchy, and figure-ground separation |
| **RefCraft** | Visual style fidelity to a reference page | Task-driven attention prioritization under information density |
| **ScreenProof** | Detection of planted UI defects/bugs | Whether an otherwise valid layout fails to direct gaze to key elements |
| **EyeMap-Bench (Ours)** | **Predicted human fixation alignment on primary targets vs. distractors** | **Bridges perceptual vision science with deterministic DOM/layout grading** |

---

## 2. Expert-Quality Tasks (`tasks/`)

Each task in `tasks/*.json` specifies a realistic UI scenario with explicit **Primary Targets** (`target_ids`) and **Low-Priority Distractors** (`distractor_ids`) grounded in established UX hierarchy principles:

1. **`task_01_pricing` — SaaS Tiered Pricing Card:** Primary CTA (`#primary-cta`) and recommended tier price (`#primary-price`) must dominate visual fixation over billing footnotes (`#footnote`).
2. **`task_02_clinical_alert` — High-Density Patient Triage Banner:** Critical allergy/dosage warning (`#critical-alert`) and acknowledgment button (`#ack-btn`) must stand out above dense vitals metadata (`#secondary-meta`).
3. **`task_03_checkout_flow` — Cluttered E-Commerce Summary:** Final order confirmation (`#place-order-btn`) and total due (`#order-total`) must capture attention over promotional upsells (`#promo-banner`).
4. *(Add remaining tasks from `tasks/` here with 1-line UX rationale each)*

---

## 3. A Grader You Can Trust (`grade.py`)

Our grading pipeline is **100% deterministic code** (no LLM-as-a-judge variance) and runs headless in seconds:

1. **Headless DOM Rendering:** Renders the model's HTML/CSS at a fixed `1280×800` viewport via Playwright and extracts exact rendered bounding boxes (`getBoundingClientRect()`) for all target and distractor IDs.
2. **Perceptual Saliency Mapping:** Computes a normalized visual saliency heatmap using OpenCV's Spectral Residual algorithm (`StaticSaliencySpectralResidual`) smoothed with a Gaussian kernel to approximate foveal fixation spread.
3. **Gaze Share & Anti-Gaming Scoring (`0–100`):**
   * **Target Gaze Share (70 pts):** Fraction of the top-15% fixation hotspot pixels landing inside `target_ids`.
   * **Above-the-Fold Visibility (30 pts):** Verifies all primary targets render visibly within the initial viewport without scrolling.
   * **Distractor Penalty (-30 pts max):** Penalizes hotspot leakage onto low-priority footnotes, upsells, or secondary metadata.
   * **Anti-Gaming Area Guardrail:** Automatically fails (`score = 0`) submissions where target elements exceed 25% of total viewport area (preventing giant full-screen button exploits).

### Calibration & Human Sanity Check (`calibration/`)
We validated `grade.py` against paired `good.html` vs. `bad.html` reference layouts designed by our team:
* **Good Visual Hierarchy Reference (`calibration/pricing_good.html`):** **[XX.X] / 100** *(hotspots concentrated on `#primary-cta` and `#primary-price`)*
* **Poor Visual Hierarchy Reference (`calibration/pricing_bad.html`):** **[XX.X] / 100** *(hotspots scattered across footer clutter)*

---

## 4. Results That Separate Models (`results/summary.json`)

*(Replace placeholder values below with your `results/summary.json` outputs)*

| Model | Overall Score (0–100) | Avg. Target Gaze Share | Avg. Distractor Share | Above-the-Fold Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Claude 3.5 Sonnet** | **[XX.X]** | [XX.X%] | [X.X%] | [100%] |
| **GPT-4o** | **[XX.X]** | [XX.X%] | [X.X%] | [100%] |
| **Gemini 2.5 Flash** | **[XX.X]** | [XX.X%] | [X.X%] | [100%] |
| **GPT-4o-mini** | **[XX.X]** | [XX.X%] | [X.X%] | [XX%] |

### Visual Comparison (Figma Inspector & Heatmap Overlays)
* **Figma Interactive Prototype:** `[Paste your public view-only Figma link here]`
* *(Drop exported PNGs from `results/<model>/<task>/heatmap_overlay.png` or your Figma side-by-side frame into an `assets/` folder and link them here: `![Heatmap Comparison](assets/heatmap_comparison.png)`)*

---

## 5. Reproducibility & Quickstart

### Local Setup
```bash
git clone https://github.com/jerryc310/AmazingAILab.git
cd AmazingAILab
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
