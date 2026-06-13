import os
import json
import ast
import tempfile
import importlib.util
from typing import List, Dict, Any, Tuple
import argparse
from tqdm import tqdm

from extract_from_csv import get_function_meta


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _index_meta_by_id(csv_path: str) -> Dict[int, Dict[str, Any]]:
    items = get_function_meta(csv_path)
    return {int(it["id"]): it for it in items}


def _index_generated_tests(path: str) -> Dict[int, List[str]]:
    data = _load_json(path)
    out: Dict[int, List[str]] = {}
    for row in data:
        try:
            rid = int(row.get("id"))
        except Exception:
            continue
        tests = row.get("similar_tests") or []
        if isinstance(tests, list):
            out[rid] = [str(x) for x in tests]
    return out


def _sanitize_code(text: str) -> str:
    s = (text or "").strip()
    s = s.strip("` \n").replace("python\n", "").strip()
    return s


def _exec_module_from_source(source_code: str):
    with tempfile.TemporaryDirectory() as td:
        mod_path = os.path.join(td, "solution_mod.py")
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write(source_code + "\n")
        spec = importlib.util.spec_from_file_location("solution_mod", mod_path)
        module = importlib.util.module_from_spec(spec)  # type: ignore
        assert spec and spec.loader
        spec.loader.exec_module(module)  # type: ignore
        # Build namespace of public attributes
        ns = {k: getattr(module, k) for k in dir(module) if not k.startswith("__")}
        return ns


def run_asserts_on_code(code: str, tests: List[str]) -> Tuple[int, int, List[Dict[str, Any]]]:
    """Execute each assert in tests against the provided code.

    Returns (passed_count, failed_count, details)
    where details is a list of {test, passed, error?} in order.
    """
    code = _sanitize_code(code)
    try:
        ns = _exec_module_from_source(code)
    except Exception as e:
        details = [{"test": t, "passed": False, "error": f"definition_error: {repr(e)}"} for t in tests]
        return 0, len(tests), details

    passed = 0
    failed = 0
    details: List[Dict[str, Any]] = []
    for t in tests:
        try:
            ast.parse(t)
        except Exception as e:
            details.append({"test": t, "passed": False, "error": f"invalid_test_syntax: {repr(e)}"})
            failed += 1
            continue
        try:
            exec(t, {}, ns)
            details.append({"test": t, "passed": True})
            passed += 1
        except AssertionError as e:
            details.append({"test": t, "passed": False, "error": f"assertion_error: {repr(e)}"})
            failed += 1
        except Exception as e:
            details.append({"test": t, "passed": False, "error": f"exception: {repr(e)}"})
            failed += 1
    return passed, failed, details


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine generated tests with originals and evaluate retry code")
    parser.add_argument("--csv_path", default="dev_v2.csv", help="Path to dev_v2.csv for original tests")
    parser.add_argument("--retry_input", default="retry_results.json", help="Path to retry results JSON (id, response)")
    parser.add_argument("--generated_tests", default="generated_similar_tests.json", help="Path to generated tests JSON")
    parser.add_argument("--out", default="combined_test_results.json", help="Output JSON path")
    parser.add_argument("--max", type=int, default=None, help="Max number of IDs to process")
    args = parser.parse_args()

    retry_data = _load_json(args.retry_input)
    tests_index = _index_generated_tests(args.generated_tests)
    meta_index = _index_meta_by_id(args.csv_path)

    out: List[Dict[str, Any]] = []

    # Build sequence of items to process
    entries = [row for row in retry_data if isinstance(row, dict) and "id" in row]
    if args.max is not None:
        entries = entries[: args.max]

    progress = tqdm(entries, desc="Testing", unit="id", dynamic_ncols=True)
    for row in progress:
        rid = int(row.get("id"))
        code = row.get("response", "") or ""
        code = _sanitize_code(code)
        meta = meta_index.get(rid, {})
        func_name = meta.get("name", "")
        original_tests: List[str] = meta.get("tests") or []
        generated_tests: List[str] = tests_index.get(rid, [])

        tests: List[str] = list(original_tests) + list(generated_tests)
        progress.set_postfix_str(f"tests={len(tests)}")
        if not code.strip():
            out.append({
                "id": rid,
                "response": code,
                "passed": 0,
                "failed": len(tests),
                "total": len(tests),
                "results": [{"test": t, "passed": False, "error": "no_code"} for t in tests],
            })
            continue

        p_cnt, f_cnt, details = run_asserts_on_code(code, tests)
        out.append({
            "id": rid,
            "response": code,
            "passed": p_cnt,
            "failed": f_cnt,
            "total": len(tests),
            "results": details,
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved combined test results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


