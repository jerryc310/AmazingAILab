# Chew — Design Judgment & Critique Benchmark
**Team 76 — Design Track | Cornell Frontier AI Hackathon**

**Chew** evaluates whether LLMs can design like a product designer across **Utility** (persona fit & task completion), **Consistency** (design-system token & DOM adherence), and **Craft** (editorial hierarchy, WCAG contrast, and anti-slop restraint)—and tests how pre-generation critique loops (`A_direct` vs. `B_generic_critique` vs. `C_specialized_critique`) impact design quality and token cost.

- **Interactive Figma Prototype:** [Chew Full Flow](https://www.figma.com/design/SMf1dpHR9eVprckPmBmBkT/chew?node-id=40-497&t=4MFExQYfpy2WsKXt-1)
- **Evaluated Models:** `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` (24 paired runs across 4 tasks × 3 critique conditions)

---

## 1. Why Existing Evals Miss Design Judgment
Existing UI/UX benchmarks test surface aesthetics, pixel replication, or isolated bug detection without modeling user personas, design-system token constraints, or pre-generation design critique:

| Benchmark | What It Measures | What It Misses |
| :--- | :--- | :--- |
| **UI-Bench / Design Arena** | Blind human aesthetic preference ("which looks nicer?") | Persona fit, older-adult legibility, and functional task completion |
| **open-design-system-bench** | CSS design-token & component compliance | Perceptual attention hierarchy and anti-slop editorial craft |
| **RefCraft** | Visual style fidelity to a reference screenshot | Generative design judgment when adapting to new personas or constraints |
| **ScreenProof** | Detection of planted UI defects | How pre-generation design critique alters downstream UI quality |
| **Chew (Ours)** | **Utility + Consistency + Craft** across Direct, Generic, and 3-Critic Panels | Connects multi-perspective design critique with deterministic DOM, WCAG, and saliency grading |

---

## 2. Tasks (`tasks/`)
Our benchmark evaluates four targeted product-design tasks spanning the three pillars:

1. **`task_01_utility_persona_swap` (Utility):** Adapts a dense financial/transit interface for an older-adult persona requiring high-contrast legibility, unambiguous primary actions, and forgiving interaction targets.
2. **`task_02_utility_find_the_flaw` (Utility):** Audits and repairs a flawed checkout interface containing planted UX defects (hidden total price, dead-end error recovery, and keyboard focus traps) without introducing regressions.
3. **`task_03_consistency_system_extension` (Consistency):** Extends an existing alert/dashboard component kit using strictly defined CSS design tokens (`var(--...)`) and required target IDs (`#critical-alerts-toggle`).
4. **`task_04_craft_escape_slop` (Craft):** Designs an editorial cultural-event interface governed by strict typographic hierarchy, negative space, and palette restraint—penalizing generic AI gradient clichés.

---

## 3. Deterministic Grader (`grade.py`) & Critique Pipeline (`run_eval.py`)
Submissions are rendered headless in Chromium via Playwright at a fixed `1280×800` viewport and graded deterministically across three layers:

- **DOM & Computed-Style Inspection:** Verifies required semantic landmarks, target element visibility/bounding boxes (`getBoundingClientRect()`), keyboard focusability, and strict CSS token usage (`var(--...)`) vs. hardcoded overrides.
- **Perceptual & Accessibility Checks:** Computes WCAG 2.1 contrast ratios on rendered text/background pairs and analyzes OpenCV visual saliency (`StaticSaliencySpectralResidual`) to confirm primary CTAs dominate visual fixation over distractors.
- **Critical Failure Gates & Efficiency Accounting:** Flags blocking usability or missing-element violations (`0.0` critical gate) separately from pillar averages, while logging prompt/completion tokens, structured critique issues logged, and wall-clock latency across:
  - **`A_direct`:** Single-shot HTML generation from the task brief.
  - **`B_generic_critique`:** Plan $\rightarrow$ generic single-critic review $\rightarrow$ HTML generation.
  - **`C_specialized_critique`:** Plan $\rightarrow$ structured JSON review from a 3-critic panel (**UX Researcher**, **Design Systems Lead**, **Art Director**) $\rightarrow$ HTML generation.

---

## 4. Results (`results/summary.json`)

| Model | Condition | Overall | Utility | Consistency | Craft | Total Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `A_direct` | 65.75 | 67.24 | 75.00 | 55.00 | cached |
| `gemini-3.5-flash-lite` | `B_generic_critique` | 68.33 | 68.75 | 75.00 | 61.25 | cached |
| `gemini-3.5-flash-lite` | **`C_specialized_critique`** | **68.62** | 63.36 | 75.00 | **67.50** | cached |
| `gemini-3.1-flash-lite` | `A_direct` | 65.54 | 57.86 | 75.00 | 63.75 | 4,732 |
| `gemini-3.1-flash-lite` | **`B_generic_critique`** | **88.08** | **76.74** | **100.00** | **87.50** | 17,018 |
| `gemini-3.1-flash-lite` | `C_specialized_critique` | 69.18 | 67.55 | 72.50 | 67.50 | 22,835 |

### Key Empirical Findings
- **Pre-generation critique consistently outperforms one-shot prompting:** Both `B_generic_critique` (+2.58 on `3.5-flash-lite`, +22.54 on `3.1-flash-lite`) and `C_specialized_critique` (+2.87 on `3.5-flash-lite`, +3.64 on `3.1-flash-lite`) beat `A_direct`, lifting `task_01_utility_persona_swap` to **94.55–100.0** and `task_04_craft_escape_slop` to **96.67–100.0**.
- **Instruction-crowding trade-off on strict system extension (`task_03`):** Five of six runs triggered a critical failure (`0.0`) on `task_03_consistency_system_extension` by omitting `#critical-alerts-toggle`, whereas `gemini-3.1-flash-lite` under `B_generic_critique` preserved `#critical-alerts-toggle` (**68.88** overall, **100.0** Consistency). While `C_specialized_critique` surfaces rich structured design issues (5–6 issues/task, 22 total), verbose multi-critic JSON prompts (22,835 tokens) can crowd out strict DOM ID constraints on compact models compared to concise self-critique (17,018 tokens).

---

## 5. Reproducibility & One-Command Judge Verification

Clone the repository and re-run the deterministic Playwright + OpenCV grader offline against all committed HTML submissions in ~10 seconds (no API key required):

```bash
git clone [https://github.com/jerryc310/AmazingAILab.git](https://github.com/jerryc310/AmazingAILab.git)
cd AmazingAILab
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
python run_eval.py --grade-only
