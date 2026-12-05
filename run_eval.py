import argparse
import json
import os
import re
import time
from pathlib import Path
from openai import OpenAI
from grade import grade_submission

GENERATOR_SYSTEM = (
    "You are a senior UI/UX engineer. Output ONLY a complete, self-contained HTML file "
    "(with concise inline <style>, under 120 lines of CSS) that fulfills the design specification. "
    "Ensure every required element ID is present and visible. Do not include explanations or markdown prose."
)

PLANNER_SYSTEM = (
    "You are a senior product designer. Before writing HTML, produce a concise, structured "
    "design plan covering: (1) layout & visual hierarchy, (2) accessibility & persona adaptations, "
    "(3) CSS tokens & component classes, and (4) typography & color restraint. Keep under 180 words."
)

GENERIC_CRITIC_SYSTEM = (
    "You are a design reviewer. Inspect the proposed design plan against the task brief, "
    "identify weak spots, and propose concrete improvements in bullet points. Keep under 160 words."
)

SPECIALIZED_CRITIC_SYSTEM = (
    "You are a panel of three specialized design critics reviewing a pre-generation design plan:\n"
    "1. UX Researcher / Usability Expert (persona fit, hierarchy, WCAG contrast, keyboard/touch targets, distractor resistance)\n"
    "2. Design Systems Lead (CSS token adherence, component class reuse, consistent radii/fonts)\n"
    "3. Art Director (editorial typography, spatial rhythm, brand palette adherence, zero generic AI gradient slop)\n"
    "Output ONLY a valid JSON array of concrete issue objects with keys: "
    "{\"issue_id\", \"critic\", \"target_element\", \"severity\", \"rationale\", \"recommended_change\"}."
)


def get_client_and_models(grade_only: bool = False) -> tuple[OpenAI | None, list[dict]]:
    default_gemini_models = [
        {"name": "gemini-3.5-flash-lite", "model_id": "gemini-3.5-flash-lite"},
        {"name": "gemini-3.1-flash-lite", "model_id": "gemini-3.1-flash-lite"},
    ]

    if os.environ.get("EVAL_MODELS"):
        custom = [m.strip() for m in os.environ["EVAL_MODELS"].split(",") if m.strip()]
        models = [{"name": m, "model_id": m} for m in custom]
    else:
        models = default_gemini_models

    if grade_only:
        return None, models

    if os.environ.get("GEMINI_API_KEY"):
        client = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=120.0,
            max_retries=0,
        )
        return client, models

    if os.environ.get("OPENAI_API_KEY"):
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=120.0, max_retries=1)
        if not os.environ.get("EVAL_MODELS"):
            models = [
                {"name": "gpt-4o", "model_id": "gpt-4o"},
                {"name": "gpt-4o-mini", "model_id": "gpt-4o-mini"},
            ]
        return client, models

    raise EnvironmentError("Set GEMINI_API_KEY or OPENAI_API_KEY, or pass --grade-only to verify cached submissions.")


def extract_html(raw_text: str) -> str:
    match = re.search(r"```(?:html)?\s*(<!DOCTYPE html.*|<html.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _chat(client: OpenAI, model_id: str, system_prompt: str, user_prompt: str, stats: dict, label: str) -> str:
    kwargs = {
        "model": model_id,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if "gemini" in model_id:
        kwargs["reasoning_effort"] = "low"

    for attempt in range(2):
        print(f"    -> {label} ({model_id})...", end=" ", flush=True)
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - t0
            stats["wall_clock_sec"] += elapsed
            if getattr(resp, "usage", None):
                stats["prompt_tokens"] += getattr(resp.usage, "prompt_tokens", 0) or 0
                stats["completion_tokens"] += getattr(resp.usage, "completion_tokens", 0) or 0
            print(f"done ({elapsed:.1f}s)", flush=True)
            time.sleep(4)
            return resp.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "503" in err_str) and attempt == 0:
                print("transient rate/server limit, waiting 20s...", flush=True)
                time.sleep(20)
            else:
                raise
    return ""


def run_condition(client: OpenAI, model_id: str, task: dict, condition: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"prompt_tokens": 0, "completion_tokens": 0, "wall_clock_sec": 0.0, "critique_issues_logged": 0}
    brief = task["prompt"]

    if condition == "A_direct":
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, brief, stats, "Generating HTML")

    elif condition == "B_generic_critique":
        initial_plan = _chat(client, model_id, PLANNER_SYSTEM, f"Task Brief:\n{brief}", stats, "Planning")
        (out_dir / "initial_plan.txt").write_text(initial_plan, encoding="utf-8")

        critique = _chat(
            client,
            model_id,
            GENERIC_CRITIC_SYSTEM,
            f"Task Brief:\n{brief}\n\nProposed Plan:\n{initial_plan}",
            stats,
            "Generic critique",
        )
        (out_dir / "generic_critique.txt").write_text(critique, encoding="utf-8")

        gen_prompt = (
            f"Task Brief:\n{brief}\n\nInitial Plan:\n{initial_plan}\n\n"
            f"Review Feedback to Incorporate:\n{critique}\n\nGenerate the final HTML now."
        )
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, gen_prompt, stats, "Generating revised HTML")

    elif condition == "C_specialized_critique":
        initial_plan = _chat(client, model_id, PLANNER_SYSTEM, f"Task Brief:\n{brief}", stats, "Planning")
        (out_dir / "initial_plan.txt").write_text(initial_plan, encoding="utf-8")

        critique_json = _chat(
            client,
            model_id,
            SPECIALIZED_CRITIC_SYSTEM,
            f"Task Brief:\n{brief}\n\nProposed Plan:\n{initial_plan}",
            stats,
            "Specialized critique panel",
        )
        (out_dir / "specialized_critique.json").write_text(critique_json, encoding="utf-8")
        try:
            cleaned = re.sub(r"^```(?:json)?|```$", "", critique_json.strip(), flags=re.MULTILINE).strip()
            parsed_issues = json.loads(cleaned)
            if isinstance(parsed_issues, list):
                stats["critique_issues_logged"] = len(parsed_issues)
        except Exception:
            pass

        gen_prompt = (
            f"Task Brief:\n{brief}\n\nInitial Plan:\n{initial_plan}\n\n"
            f"Specialized Critique Panel Issues (resolve all valid blockers & high-severity items):\n{critique_json}\n\n"
            "Generate the final HTML now."
        )
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, gen_prompt, stats, "Generating revised HTML")

    else:
        raise ValueError(f"Unknown condition: {condition}")

    html_code = extract_html(raw_html)
    html_path = out_dir / "submission.html"
    html_path.write_text(html_code, encoding="utf-8")

    stats["total_tokens"] = stats["prompt_tokens"] + stats["completion_tokens"]
    stats["wall_clock_sec"] = round(stats["wall_clock_sec"], 2)
    return {"html_path": str(html_path), "efficiency": stats}


def load_or_adopt_cached(run_dir: Path, task_file: Path, task: dict) -> dict | None:
    record_path = run_dir / "run_record.json"
    if record_path.exists():
        try:
            data = json.loads(record_path.read_text(encoding="utf-8"))
            if "error" not in data:
                return data
        except Exception:
            pass

    # If submission.html already exists from a prior run, re-grade locally with 0 API calls and cache it
    html_path = run_dir / "submission.html"
    if html_path.exists() and html_path.stat().st_size > 50:
        grade = grade_submission(str(task_file), str(html_path), out_dir=str(run_dir))
        record = {
            "task_id": task["task_id"],
            "pillar": task.get("pillar", "General"),
            "score": grade.get("score", 0.0),
            "pillar_scores": grade.get("pillar_scores", {}),
            "critical_failures": grade.get("critical_failures", []),
            "efficiency": {"total_tokens": 0, "wall_clock_sec": 0.0},
        }
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record

    return None


def main():
    parser = argparse.ArgumentParser(description="Run Chew Design Judgment Benchmark")
    parser.add_argument("--grade-only", action="store_true", help="Re-grade existing submission.html files offline.")
    parser.add_argument("--force", action="store_true", help="Ignore cached files and regenerate all tasks.")
    args = parser.parse_args()

    task_files = sorted(Path("tasks").glob("*.json"))
    if not task_files:
        print("No JSON tasks found in tasks/. Add task JSONs first.")
        return

    client, models = get_client_and_models(grade_only=args.grade_only)
    conditions = ["A_direct", "B_generic_critique", "C_specialized_critique"]
    results_root = Path("results")
    results_root.mkdir(exist_ok=True)
    summary = {}

    for m in models:
        model_name = m["name"]
        summary[model_name] = {}
        print(f"\n================ Evaluating {model_name} ({m['model_id']}) ================", flush=True)

        for cond in conditions:
            cond_records = []
            print(f"\n--- Condition: {cond} ---", flush=True)

            for tf in task_files:
                task = json.loads(tf.read_text(encoding="utf-8"))
                tid = task["task_id"]
                run_dir = results_root / model_name / cond / tid
                print(f"  [{tid}]", flush=True)

                cached = None if args.force else load_or_adopt_cached(run_dir, tf, task)

                if args.grade_only:
                    html_path = run_dir / "submission.html"
                    if not html_path.exists():
                        print("    -> No cached submission.html found, skipping.", flush=True)
                        continue
                    print("    -> Re-grading cached submission.html (offline)...", end=" ", flush=True)
                    grade = grade_submission(str(tf), str(html_path), out_dir=str(run_dir))
                    print("done", flush=True)
                    eff = cached.get("efficiency", {"total_tokens": 0, "wall_clock_sec": 0.0}) if cached else {"total_tokens": 0, "wall_clock_sec": 0.0}
                    record = {
                        "task_id": tid,
                        "pillar": task.get("pillar", "General"),
                        "score": grade.get("score", 0.0),
                        "pillar_scores": grade.get("pillar_scores", {}),
                        "critical_failures": grade.get("critical_failures", []),
                        "efficiency": eff,
                    }
                    (run_dir / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                elif cached is not None:
                    print("    -> Loaded/adopted cached submission (0 API calls used)", flush=True)
                    record = cached
                else:
                    try:
                        artifact = run_condition(client, m["model_id"], task, cond, run_dir)
                        print("    -> Rendering & grading...", end=" ", flush=True)
                        grade = grade_submission(str(tf), artifact["html_path"], out_dir=str(run_dir))
                        print("done", flush=True)
                        record = {
                            "task_id": tid,
                            "pillar": task.get("pillar", "General"),
                            "score": grade.get("score", 0.0),
                            "pillar_scores": grade.get("pillar_scores", {}),
                            "critical_failures": grade.get("critical_failures", []),
                            "efficiency": artifact["efficiency"],
                        }
                        (run_dir / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                    except Exception as e:
                        print(f"\n    !! ERROR: {e}", flush=True)
                        record = {"task_id": tid, "score": 0.0, "error": str(e)}

                p_scores = record.get("pillar_scores", {})
                print(
                    f"    => Overall: {record['score']} | "
                    f"U:{p_scores.get('Utility', 0)} C:{p_scores.get('Consistency', 0)} Cr:{p_scores.get('Craft', 0)}",
                    flush=True,
                )
                cond_records.append(record)

            n = max(1, len(cond_records))
            summary[model_name][cond] = {
                "overall": round(sum(r.get("score", 0.0) for r in cond_records) / n, 2),
                "Utility": round(sum(r.get("pillar_scores", {}).get("Utility", 0.0) for r in cond_records) / n, 2),
                "Consistency": round(sum(r.get("pillar_scores", {}).get("Consistency", 0.0) for r in cond_records) / n, 2),
                "Craft": round(sum(r.get("pillar_scores", {}).get("Craft", 0.0) for r in cond_records) / n, 2),
                "total_tokens": sum(r.get("efficiency", {}).get("total_tokens", 0) for r in cond_records),
                "tasks": cond_records,
            }

    summary_path = results_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark & critique comparison results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
