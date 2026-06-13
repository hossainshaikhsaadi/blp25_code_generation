import os
import ast
import json
import argparse
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

from extract_from_csv import get_function_meta


def _load_retry_code_map(path: str) -> Dict[int, str]:
    """Load a mapping from id -> code (response) from retry results JSON."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    out: Dict[int, str] = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        if "id" not in row:
            continue
        try:
            rid = int(row.get("id"))
        except Exception:
            continue
        code = str(row.get("response", "") or "").strip()
        if code:
            out[rid] = code
    return out


def build_testgen_prompt(func_name: str, args: List[str], sample_assert: str, expected_count: int, code_context: str = "") -> str:
    signature = f"def {func_name}({', '.join(args)}):"
    code_block = f"\nReference implementation (do not modify; for behavioral context only):\n```python\n{code_context}\n```\n" if code_context else "\n"
    return (
        "You are GPT-5. Generate pytest-style assertion tests for the target function.\n"
        f"Task: Generate {expected_count} assertion test cases similar to the given sample.\n"
        "Constraints:\n"
        f"- Return ONLY a valid Python list literal of exactly {expected_count} strings.\n"
        "- Each string must be a single pytest-style assert statement that calls the target function.\n"
        "- Do NOT include any explanation, prefixes, or backticks; return the list only.\n"
        "- Ensure the asserts are syntactically valid and runnable (no undefined helper names).\n"
        "- Vary inputs and edge cases; keep consistent style with the sample.\n"
        "- The tests must be DISTINCT: do not repeat identical argument lists or expected outputs.\n"
        "- Avoid trivial duplicates like only whitespace or quote changes; make inputs meaningfully different.\n"
        "- Use only Python literals/constructs in arguments; no imports or I/O.\n"
        f"\nTarget function signature (for reference):\n{signature}\n"
        f"\nSample assert (style reference):\n{sample_assert}\n"
        f"{code_block}"
        f"Output: A Python list with {expected_count} strings, each starting with 'assert '."
    )


def call_openai_model(model: str, prompt: str, api_key: str) -> str:
    """Call OpenAI's API with an explicit OpenAI API key (no base_url)."""
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai package not installed. Run: pip install openai") from e
    if not api_key:
        raise RuntimeError("openai_api_key not provided for OpenAI call")
    client = OpenAI(api_key="")
    resp = client.responses.create(
        model="gpt-5",
    	reasoning={"effort": "low"},
    	input=[{"role": "user", "content": prompt}]
    )
    return resp.output_text


def parse_assert_list(text: str) -> List[str]:
    s = text.strip().strip('`')
    try:
        value = ast.literal_eval(s)
        if isinstance(value, list):
            return [str(x) for x in value]
    except Exception:
        pass
    return []


def _canonicalize_assert(assert_line: str) -> str:
    """Canonicalize an assert string to detect duplicates robustly.

    Prefer AST round-trip via ast.unparse if available; otherwise normalize whitespace and quotes.
    """
    try:
        tree = ast.parse(assert_line)
        # Python 3.9+: ast.unparse
        unparse = getattr(ast, "unparse", None)
        if callable(unparse):
            return unparse(tree)
    except Exception:
        pass
    # Fallback: normalize whitespace and quotes
    s = assert_line.strip().replace('"', "'")
    # collapse all whitespace runs
    s = " ".join(s.split())
    return s


def filter_valid_unique_asserts(asserts: List[str], func_name: str, limit: int = 20) -> List[str]:
    """Keep only valid, unique pytest-style asserts referencing func_name, up to limit.

    Validation rules:
    - string starting with 'assert '
    - references func_name somewhere in the text
    - parses via ast.parse
    - uniqueness enforced via canonicalization
    """
    kept: List[str] = []
    seen: set = set()
    for a in asserts:
        if not isinstance(a, str):
            continue
        s = a.strip()
        if not s.startswith("assert "):
            continue
        if func_name not in s:
            continue
        try:
            ast.parse(s)
        except Exception:
            continue
        key = _canonicalize_assert(s)
        if key in seen:
            continue
        seen.add(key)
        kept.append(s)
        if len(kept) >= limit:
            break
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate similar tests per row (OpenAI only), optionally using code context from retry results")
    parser.add_argument("--csv_path", default="dev_v2.csv", help="Path to dev_v2.csv")
    parser.add_argument("--model", default="gpt-5", help="OpenAI model id for generation")
    parser.add_argument("--openai_api_key", default="api key", help="OpenAI API key to use for generation")
    parser.add_argument("--retry_input", default="retry_results.json", help="Path to retry results JSON for code context")
    parser.add_argument("--max", type=int, default=10, help="Max number of rows to process")
    parser.add_argument("--out", default="generated_similar_tests.json", help="Output JSON path")
    parser.add_argument("--dry_run", action="store_true", help="Print prompts only, do not call API or save")
    args = parser.parse_args()

    items = get_function_meta(args.csv_path)
    code_map = _load_retry_code_map(args.retry_input)
    results: List[Dict[str, Any]] = []

    max_rows = args.max
    total = len(items) if max_rows is None else min(len(items), max_rows)
    processed = 0
    saved = 0
    skipped = 0
    total_generated = 0
    total_selected = 0
    items_iter = items if max_rows is None else items[:total]
    progress = tqdm(items_iter, desc="Rows", unit="row", total=total, dynamic_ncols=True)
    for it in progress:
        func_name = it["name"]
        if not func_name:
            skipped += 1
            progress.set_postfix_str("no function name")
            continue
        tests: List[str] = it["tests"] or []
        if not tests:
            skipped += 1
            progress.set_postfix_str("no tests")
            continue
        sample = tests[0]
        code_context = code_map.get(int(it["id"])) or ""
        expected_count = 2  # aligned with current prompt requirements
        prompt = build_testgen_prompt(func_name, it["args"], sample, expected_count, code_context)

        if args.dry_run:
            print(f"\n[id={it['id']}] Prompt:\n{prompt}\n")
            processed += 1
            if max_rows is not None and processed >= max_rows:
                break
            else:
                continue

        # Single generation; keep only asserts that pass AST and uniqueness filters
        text = call_openai_model(model=args.model, prompt=prompt, api_key=args.openai_api_key)
        print(f"[id={it['id']}] Parsing model output...")
        asserts = parse_assert_list(text)
        print(f"[id={it['id']}] Model produced {len(asserts)} items.")
        total_generated += len(asserts)
        print(f"[id={it['id']}] Filtering valid & unique asserts...")
        generated_list = filter_valid_unique_asserts(asserts, func_name, limit=expected_count)
        print(f"[id={it['id']}] Selected {len(generated_list)} of {len(asserts)} after checks.")
        total_selected += len(generated_list)
        if not generated_list:
            print(f"[id={it['id']}] Skipped: no valid asserts after AST filtering.")
            skipped += 1
            processed += 1
            if max_rows is not None and processed >= max_rows:
                break
            else:
                continue

        results.append({
            "id": it["id"],
            "function": func_name,
            "sample_test": sample,
            "similar_tests": generated_list,
        })
        saved += 1
        processed += 1
        progress.set_postfix_str(f"saved={saved} skipped={skipped}")
        if max_rows is not None and processed >= max_rows:
            break

    if args.dry_run:
        print("Dry run enabled: not saving results.")
    else:
        print(f"Writing {len(results)} rows to {args.out}...")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(results)} rows to {args.out}")

    # Summary
    print(f"\nSummary: processed={processed}, saved={saved}, skipped={skipped}")
    print(f"Asserts: generated_total={total_generated}, selected_total={total_selected}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


