import json
import argparse
from typing import List, Dict, Any

from extract_from_csv import get_function_meta
from generate_and_test import FunctionSpec, build_prompt, call_openai, run_tests_on_code


def load_failed_ids(input_path: str) -> List[int]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    failed_ids: List[int] = []
    for obj in data:
        try:
            if obj.get("failed") is True:
                failed_ids.append(int(obj.get("id")))
        except Exception:
            continue
    return failed_ids


def build_spec_index(csv_path: str) -> Dict[int, FunctionSpec]:
    items = get_function_meta(csv_path)
    index: Dict[int, FunctionSpec] = {}
    for it in items:
        if not it["name"]:
            continue
        index[int(it["id"])] = FunctionSpec(
            id=it["id"],
            name=it["name"],
            args=it["args"],
            instruction_bn=it["instruction_bn"],
            tests=it["tests"],
        )
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry generation only for previously failed IDs.")
    parser.add_argument("--csv_path", default="dev_v2.csv", help="Path to dev_v2.csv")
    parser.add_argument("--input", default="generated_code.json", help="Path to previous results JSON")
    parser.add_argument("--out", default="retry_results.json", help="Where to save retry results JSON")
    parser.add_argument("--model", default="gpt-5", help="Model id")
    parser.add_argument("--max", type=int, default=None, help="Max number of failed IDs to retry")
    parser.add_argument("--dry_run", action="store_true", help="Only print prompts, do not call API")
    args = parser.parse_args()

    # Load original results to preserve non-failed entries (unless dry-run)
    with open(args.input, "r", encoding="utf-8") as f:
        original_results: List[Dict[str, Any]] = json.load(f)

    failed_ids = load_failed_ids(args.input)
    if not failed_ids:
        print("No failed IDs found in input.")
        return 0
    if args.max is not None:
        failed_ids = failed_ids[: args.max]

    index = build_spec_index(args.csv_path)

    retry_results: List[Dict[str, Any]] = []
    regenerated_ids: List[int] = []

    for rid in failed_ids:
        spec = index.get(rid)
        if spec is None:
            print(f"Skipping id={rid}: not found in CSV metadata")
            continue
        print(f"Retrying id={rid} name={spec.name}")
        passed = False
        code = ""
        # Attempt up to two times during retry, mirroring initial behavior
        for attempt in (1, 2):
            prompt = build_prompt(spec, failed_once=True)
            if args.dry_run:
                print("Prompt:\n" + prompt + "\n")
                code = ""
                passed = False
                break
            code = call_openai(args.model, prompt, reasoning_effort="high")
            code_stripped = code.strip()
            if code_stripped.startswith("```") and code_stripped.endswith("```"):
                code = code_stripped.strip("`")
            passed, output = run_tests_on_code(code, spec.tests, spec.name)
            if passed:
                print(f"Passed on retry attempt {attempt}: id={rid}")
                break
            else:
                print(f"Failed retry attempt {attempt} for id={rid}. Output:\n{output}")
        if not passed and not args.dry_run:
            regenerated_ids.append(rid)

        retry_results.append({
            "id": rid,
            "response": code if not args.dry_run else "",
            "failed": (not passed),
        })

    # Merge retry_results back into original_results, replacing only retried IDs
    id_to_index = {int(obj.get("id")): idx for idx, obj in enumerate(original_results) if isinstance(obj, dict) and "id" in obj}
    merged: List[Dict[str, Any]] = list(original_results)
    for obj in retry_results:
        rid = int(obj["id"])
        if rid in id_to_index:
            merged[id_to_index[rid]] = obj
        else:
            merged.append(obj)

    if args.dry_run:
        print("Dry run enabled: not saving merged results to disk.")
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        print(f"Saved retry results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


