import os
import sys
import time
import textwrap
import runpy
import tempfile
import json
import subprocess
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

from tqdm import tqdm

from extract_from_csv import get_function_meta


@dataclass
class FunctionSpec:
	id: int
	name: str
	args: List[str]
	instruction_bn: str
	tests: List[str]


def build_prompt(spec: FunctionSpec, failed_once: bool) -> str:
	status = "Think deeply. If required, define extra helper functions or classes to satisfy all tests." if failed_once else ""
	tests_block = textwrap.indent("\n".join(spec.tests), prefix='- ')
	prompt = f"""
You are GPT-5, a strict Python coding assistant.
Write ONLY a valid Python implementation for the function below. Do not include tests, imports that are not used, main guards, comments, or explanations. Only provide the function definition and helper code inside the same file as needed.

Constraints:
- Use the exact function name and signature.
- Make the implementation pass ALL the provided tests.
- Prefer clear, deterministic algorithms. No randomization.
- Avoid printing and input() usage.
- You may define additional helper functions and classes inside the same file if needed.

{status}

Function signature:
def {spec.name}({', '.join(spec.args)}):

Tests to satisfy (pytest-style asserts):
{tests_block}

Also consider the problem in Bengali:
{spec.instruction_bn}

Return only code, no backticks.
""".strip()
	return prompt


def call_openai(model: str, prompt: str, reasoning_effort: str = "low") -> str:
	try:
		from openai import OpenAI
	except Exception as e:
		raise RuntimeError("openai package not installed. Run: pip install openai") from e
	client = OpenAI(api_key="")
	resp = client.responses.create(
    	model="gpt-5",
    	reasoning={"effort": reasoning_effort},
    	input=[{"role": "user", "content": prompt}]
	)
	return resp.output_text


def run_tests_on_code(code: str, tests: List[str], func_name: str) -> Tuple[bool, str]:
	"""Write code to a temp file and execute test asserts in a subprocess.
	Return (passed, output)."""
	with tempfile.TemporaryDirectory() as td:
		code_path = os.path.join(td, "solution.py")
		test_path = os.path.join(td, "test_runner.py")
		with open(code_path, "w", encoding="utf-8") as f:
			f.write(code.strip() + "\n")
		# Build a small runner that imports solution and runs asserts
		lines = ["from solution import *\n"]
		for t in tests:
			lines.append(t.strip() + "\n")
		with open(test_path, "w", encoding="utf-8") as f:
			f.writelines(lines)
		# Run in subprocess to sandbox
		cmd = [sys.executable, test_path]
		proc = subprocess.run(cmd, capture_output=True, text=True, cwd=td)
		passed = proc.returncode == 0
		output = (proc.stdout or "") + (proc.stderr or "")
		return passed, output


def main():
	import argparse
	parser = argparse.ArgumentParser(description="Generate functions with GPT-5 and test them.")
	parser.add_argument("--csv_path", default="dev_v2.csv", help="dev_v2.csv")
	parser.add_argument("--model", default="gpt-5", help="OpenAI model id")
	parser.add_argument("--max", type=int, default=10, help="Max number of rows to process")
	parser.add_argument("--start_id", type=int, default=None, help="Start from a specific id")
	parser.add_argument("--dry_run", action="store_true", help="Only print prompts, do not call API")
	parser.add_argument("--out", default="generated_code.json", help="Path to save JSON with id and code")
	args = parser.parse_args()

	#api_key = os.getenv("OPENAI_API_KEY", "").strip()
	#if not args.dry_run and not api_key:
	#	print("OPENAI_API_KEY missing. Use --dry_run to preview prompts or set the env var.")
	#		return 1

	items = get_function_meta(args.csv_path)
	# Filter and limit
	selected: List[FunctionSpec] = []
	for it in items:
		if not it["name"]:
			continue
		if args.start_id is not None and it["id"] < args.start_id:
			continue
		selected.append(FunctionSpec(
			id=it["id"], name=it["name"], args=it["args"], instruction_bn=it["instruction_bn"], tests=it["tests"]
		))
		if len(selected) >= args.max:
			break

	regenerated_ids: List[int] = []
	second_attempted_ids: List[int] = []
	results: List[Dict[str, Any]] = []
	progress = tqdm(selected, desc="Generating functions", unit="func")
	for spec in progress:
		progress.set_postfix_str(f"id={spec.id} name={spec.name}")
		print(f"Generating: {spec.name}({', '.join(spec.args)}) [id={spec.id}]")
		failed_once = False
		for attempt in (1, 2):
			prompt = build_prompt(spec, failed_once)
			if args.dry_run:
				print("Prompt:\n" + textwrap.indent(prompt, prefix="  ") + "\n")
				code = ""  # dry-run
			else:
				code = call_openai(args.model, prompt)
				# Heuristic: strip code fences if present
				code_stripped = code.strip()
				if code_stripped.startswith("```") and code_stripped.endswith("```"):
					code = code_stripped.strip("`")
			passed = False
			if not args.dry_run:
				passed, output = run_tests_on_code(code, spec.tests, spec.name)
				if passed:
					print(f"Passed: {spec.name} on attempt {attempt}")
					break
				else:
					print(f"Failed attempt {attempt} for {spec.name}. Output:\n{output}")
					failed_once = True
					if attempt == 1:
						second_attempted_ids.append(spec.id)
		# Save minimal result per spec (id and response only)
		results.append({
			"id": spec.id,
			"response": code if not args.dry_run else "",
			"failed": (not passed),
		})
		if not args.dry_run and not passed:
			regenerated_ids.append(spec.id)
			print(f"Generation failed after retries for {spec.name} [id={spec.id}]")

	print("\nSummary:")
	print(f"Processed: {len(selected)}")
	print(f"Regenerated (needed second attempt): {len(regenerated_ids)} -> {regenerated_ids}")
	print(f"Second generation attempted for: {len(second_attempted_ids)} -> {second_attempted_ids}")
	# Write JSON results (array of {id, code})
	try:
		with open(args.out, "w", encoding="utf-8") as f:
			json.dump(results, f, ensure_ascii=False, indent=2)
		print(f"Saved results to {args.out}")
	except Exception as e:
		print(f"Failed to save results JSON: {e}")
	return 0


if __name__ == "__main__":
	sys.exit(main())


