"""Сборка воспроизводимого комплекта П1–П4 без .env и личных ответов."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.judge_traces import load_days
from tools.personal_review import form

ROOT = Path(__file__).resolve().parents[1]


def export(destination):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for folder in ("company", "desk", "tools", "tests", "examples"):
            shutil.copytree(ROOT / folder, work / folder,
                            ignore=shutil.ignore_patterns(".env*", "__pycache__", "*.pyc"))
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        for args in [["tools.p2_demo"]] + [
                ["tools.finish_company", "--split", split] for split in ("dev", "custom", "eval")]:
            subprocess.run([sys.executable, "-m", *args], check=True, cwd=work, env=env)
        for sub in ("p2/demo", "p34/team_3"):
            src = work / "runs" / sub
            for file in sorted(src.rglob("*.json*")):
                if file.suffix not in {".json", ".jsonl"}:
                    continue
                target = destination / sub / file.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                text = file.read_text(encoding="utf-8").replace('"runs/', '"submission/')
                if file.name == "summary.json":
                    # Длительность локального запуска зависит от машины.
                    data = json.loads(text)
                    for ep in data["episodes"]:
                        ep.pop("latency_s", None)
                    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
                target.write_text(text, encoding="utf-8")
        form(load_days(destination / "p2/demo/blind"), destination / "p2/review.html")


if __name__ == "__main__":
    export(ROOT / "submission")
