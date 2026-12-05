import json
import os
import re
import time
from pathlib import Path
from openai import OpenAI
from grade import grade_submission

GENERATOR_SYSTEM = (
    "You are a senior UI/UX engineer. Output ONLY a complete, self-contained HTML file "
    "(with inline <style>) that fulfills the design specification. "
    "Ensure every required element ID is present and visible. Do not include explanations or markdown prose."
)

PLANNER_SYSTEM = (
    "You are a senior product designer. Before writing HTML, produce a concise, structured "
    "design plan covering: (1) layout & visual hierarchy, (2) accessibility & persona adaptations, "
    "(3) CSS tokens & component classes, and (4) typography & color restraint. Keep under 250 words."
)

GENERIC_CRITIC_SYSTEM = (
    "You are a design reviewer. Inspect the proposed design plan against the task brief, "
    "identify weak spots, and propose concrete improvements in bullet points. Keep under 220 words."
)

SPECIALIZED_CRITIC_SYSTEM = (
    "You are a panel of three specialized design critics reviewing a pre-generation design plan:\n"
    "1. UX Researcher / Usability Expert (persona fit, hierarchy, WCAG contrast, keyboard/touch targets, distractor resistance)\n"
    "2. Design Systems Lead (CSS token adherence, component class reuse, consistent radii/fonts)\n"
    "3. Art Director (editorial typography, spatial rhythm, brand palette adherence, zero generic AI gradient slop)\n"
    "Output ONLY a valid JSON array of concrete issue objects with keys: "
    "{\"issue_id\", \"critic\", \"target_element\", \"severity\", \"rationale\", \"recommended_change\"}."
)


def get_client_and_models() -> tuple[OpenAI, list[dict]]:
    if os.environ.get("AI_GATEWAY_API_KEY"):
        client = OpenAI(
            api_key=os.environ["AI_GATEWAY_API_KEY"],
            base_url="https://ai-gateway.vercel.sh/v1",
            timeout=45.0,
        )
        models = [
            {"name": "claude-sonnet", "model_id": "anthropic/claude-3-5-sonnet-20241022"},
            {"name": "gpt-4o", "model_id": "openai/gpt-4o"},
            {"name": "gemini-3.8-flash", "model_id": "google/gemini-3.8-flash"},
        ]
        return client, models

    if os.environ.get("GEMINI_API_KEY"):
        client = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=45.0,
        )
        models = [
            {"name": "gemini-3.8-flash", "model_id": "gemini-3.8-flash"},
            {"name": "gemini-3.6-flash", "model_id": "gemini-3.6-flash"},
            {"name": "gemini-3.5-flash-lite", "model_id": "gemini-3.5-flash-lite"},
        ]
        return client, models

    if os.environ.get("OPENAI_API_KEY"):
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=45.0)
        models = [
            {"name": "gpt-4o", "model_id": "gpt-4o"},
            {"name": "gpt-4o-mini", "model_id": "gpt-4o-mini"},
        ]
        return client, models

    raise EnvironmentError("Set GEMINI_API_KEY, OPENAI_API_KEY, or AI_GATEWAY_API_KEY first.")


def extract_html(raw_text: str) -> str:
    match = re.search(r"```(?:html)?\s*(<!DOCTYPE html>.*|<html.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _chat(client: OpenAI, model_id: str, system_prompt: str, user_prompt: str, stats: dict) -> str:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_id,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    stats["wall_clock_sec"] += time.perf_counter() - t0
    if getattr(resp, "usage", None):
        stats["prompt_tokens"] += getattr(resp.usage, "prompt_tokens", 0) or 0
        stats["completion_tokens"] += getattr(resp.usage, "completion_tokens", 0) or 0
    return resp.choices[0].message.content or ""


def run_condition(client: OpenAI, model_id: str, task: dict, condition: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"prompt_tokens": 0, "completion_tokens": 0, "wall_clock_sec": 0.0, "critique_issues_logged": 0}
    brief = task["prompt"]

    if condition == "A_direct":
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, brief, stats)

    elif condition == "B_generic_critique":
        initial_plan = _chat(client, model_id, PLANNER_SYSTEM, f"Task Brief:\n{brief}", stats)
        (out_dir / "initial_plan.txt").write_text(initial_plan, encoding="utf-8")

        critique = _chat(
            client,
            model_id,
            GENERIC_CRITIC_SYSTEM,
            f"Task Brief:\n{brief}\n\nProposed Plan:\n{initial_plan}",
            stats,
        )
        (out_dir / "generic_critique.txt").write_text(critique, encoding="utf-8")

        gen_prompt = (
            f"Task Brief:\n{brief}\n\nInitial Plan:\n{initial_plan}\n\n"
            f"Review Feedback to Incorporate:\n{critique}\n\nGenerate the final HTML now."
        )
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, gen_prompt, stats)

    elif condition == "C_specialized_critique":
        initial_plan = _chat(client, model_id, PLANNER_SYSTEM, f"Task Brief:\n{brief}", stats)
        (out_dir / "initial_plan.txt").write_text(initial_plan, encoding="utf-8")

        critique_json = _chat(
            client,
            model_id,
            SPECIALIZED_CRITIC_SYSTEM,
            f"Task Brief:\n{brief}\n\nProposed Plan:\n{initial_plan}",
            stats,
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
        raw_html = _chat(client, model_id, GENERATOR_SYSTEM, gen_prompt, stats)

    else:
        raise ValueError(f"Unknown condition: {condition}")

    html_code = extract_html(raw_html)
    html_path = out_dir / "submission.html"
    html_path.write_text(html_code, encoding="utf-8")

    stats["total_tokens"] = stats["prompt_tokens"] + stats["completion_tokens"]
    stats["wall_clock_sec"] = round(stats["wall_clock_sec"], 2)
    return {"html_path": str(html_path), "efficiency": stats}


def main():
    task_files = sorted(Path("tasks").glob("*.json"))
    if not task_files:
        print("No JSON tasks found in tasks/. Add task JSONs first.")
        return

    client, models = get_client_and_models()
    conditions = ["A_direct", "B_generic_critique", "C_specialized_critique"]
    results_root = Path("results")
    results_root.mkdir(exist_ok=True)
    summary = {}

    for m in models:
        model_name = m["name"]
        summary[model_name] = {}
        print(f"\n================ Evaluating {model_name} ({m['model_id']}) ================")

        for cond in conditions:
            cond_records = []
            print(f"\n--- Condition: {cond} ---")

            for tf in task_files:
                task = json.loads(tf.read_text(encoding="utf-8"))
                tid = task["task_id"]
                run_dir = results_root / model_name / cond / tid

                try:
                    artifact = run_condition(client, m["model_id"], task, cond, run_dir)
                    grade = grade_submission(str(tf), artifact["html_path"], out_dir=str(run_dir))
                    time.sleep(2)
                    record = {
                        "task_id": tid,
                        "pillar": task.get("pillar", "General"),
                        "score": grade.get("score", 0.0),
                        "pillar_scores": grade.get("pillar_scores", {}),
                        "critical_failures": grade.get("critical_failures", []),
                        "efficiency": artifact["efficiency"],
                    }
                except Exception as e:
                    record = {"task_id": tid, "score": 0.0, "error": str(e)}

                p_scores = record.get("pillar_scores", {})
                print(
                    f"  [{tid}] Overall: {record['score']} | "
                    f"U:{p_scores.get('Utility', 0)} C:{p_scores.get('Consistency', 0)} Cr:{p_scores.get('Craft', 0)}"
                )
                cond_records.append(record)

            n = max(1, len(cond_records))
            avg_overall = round(sum(r.get("score", 0.0) for r in cond_records) / n, 2)
            avg_utility = round(sum(r.get("pillar_scores", {}).get("Utility", 0.0) for r in cond_records) / n, 2)
            avg_consistency = round(sum(r.get("pillar_scores", {}).get("Consistency", 0.0) for r in cond_records) / n, 2)
            avg_craft = round(sum(r.get("pillar_scores", {}).get("Craft", 0.0) for r in cond_records) / n, 2)
            total_tokens = sum(r.get("efficiency", {}).get("total_tokens", 0) for r in cond_records)

            summary[model_name][cond] = {
                "overall": avg_overall,
                "Utility": avg_utility,
                "Consistency": avg_consistency,
                "Craft": avg_craft,
                "total_tokens": total_tokens,
                "tasks": cond_records,
            }

    summary_path = results_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark & critique comparison results to {summary_path}")


if __name__ == "__main__":
    main()
