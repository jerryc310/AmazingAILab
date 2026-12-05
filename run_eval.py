import json
import os
import re
from pathlib import Path
from openai import OpenAI
from grade import grade_submission

SYSTEM_PROMPT = (
    "You are a senior UI/UX engineer. Output ONLY a complete, self-contained HTML file "
    "(with inline <style>) that fulfills the user's design specification. "
    "Ensure every required element ID is present and visible. Do not include explanations."
)


def get_client_and_models() -> tuple[OpenAI, list[dict]]:
    if os.environ.get("AI_GATEWAY_API_KEY"):
        client = OpenAI(
            api_key=os.environ["AI_GATEWAY_API_KEY"],
            base_url="https://ai-gateway.vercel.sh/v1",
        )
        models = [
            {"name": "claude-sonnet", "model_id": "anthropic/claude-3-5-sonnet-20241022"},
            {"name": "gpt-4o", "model_id": "openai/gpt-4o"},
            {"name": "gemini-flash", "model_id": "google/gemini-2.5-flash"},
        ]
        return client, models

    if os.environ.get("GEMINI_API_KEY"):
        client = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        models = [
            {"name": "gemini-2.5-pro", "model_id": "gemini-2.5-pro"},
            {"name": "gemini-2.5-flash", "model_id": "gemini-2.5-flash"},
        ]
        return client, models

    if os.environ.get("OPENAI_API_KEY"):
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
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


def main():
    task_files = sorted(Path("tasks").glob("*.json"))
    if not task_files:
        print("No JSON tasks found in tasks/. Add at least one task file first.")
        return

    client, models = get_client_and_models()
    results_root = Path("results")
    results_root.mkdir(exist_ok=True)
    leaderboard = {}

    for m in models:
        model_name = m["name"]
        model_dir = results_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        task_scores = []

        print(f"\n=== Evaluating {model_name} ({m['model_id']}) ===")
        for tf in task_files:
            task = json.loads(tf.read_text(encoding="utf-8"))
            tid = task["task_id"]
            task_out_dir = model_dir / tid
            task_out_dir.mkdir(parents=True, exist_ok=True)
            html_path = task_out_dir / "submission.html"

            try:
                resp = client.chat.completions.create(
                    model=m["model_id"],
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task["prompt"]},
                    ],
                )
                html_code = extract_html(resp.choices[0].message.content)
                html_path.write_text(html_code, encoding="utf-8")

                grade = grade_submission(str(tf), str(html_path), out_dir=str(task_out_dir))
            except Exception as e:
                grade = {"score": 0.0, "error": str(e)}

            print(f"  [{tid}] Score: {grade.get('score', 0.0)}")
            task_scores.append({"task_id": tid, **grade})

        avg_score = round(sum(t.get("score", 0.0) for t in task_scores) / len(task_scores), 2)
        leaderboard[model_name] = {
            "average_score": avg_score,
            "tasks": task_scores,
        }

    summary_path = results_root / "summary.json"
    summary_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {summary_path}")


if __name__ == "__main__":
    main()
