import csv
import re
import ast
from typing import List, Tuple, Dict, Any, Optional


def _read_rows(csv_path: str) -> List[Dict[str, str]]:
	with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
		reader = csv.DictReader(f)
		return list(reader)


def _extract_function_name_from_instruction_cell(instruction_cell: str) -> str:
	if not instruction_cell:
		return ""
	lines = [ln.strip() for ln in instruction_cell.splitlines() if ln.strip()]
	# Prefer the last non-empty line
	candidate_line = lines[-1] if lines else ""
	match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", candidate_line)
	if match:
		return match.group(1)
	# Fallback: search anywhere in the cell (multiline)
	match = re.search(r"(^|\s)([A-Za-z_][A-Za-z0-9_]*)\s*\(", instruction_cell, flags=re.MULTILINE)
	if match:
		return match.group(2)
	return ""


def _extract_signature_from_instruction_cell(instruction_cell: str) -> Tuple[str, List[str]]:
	"""Return (function_name, [arg1, arg2, ...]) if a signature-like line is present.

	We look for the last non-empty line (often the example signature), then parse
	function name and comma-separated args from within parentheses.
	"""
	if not instruction_cell:
		return "", []
	lines = [ln.strip() for ln in instruction_cell.splitlines() if ln.strip()]
	candidate_line = lines[-1] if lines else ""
	match = re.search(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", candidate_line)
	if not match:
		# Fallback: search anywhere
		match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", instruction_cell, flags=re.MULTILINE)
		if not match:
			return _extract_function_name_from_instruction_cell(instruction_cell), []
	func_name = match.group(1)
	args_str = match.group(2).strip()
	if not args_str:
		return func_name, []
	# Split args by commas, handle simple default forms, strip spaces
	args: List[str] = []
	for part in args_str.split(','):
		name = part.strip()
		# Remove type hints and defaults conservatively: split on '=' and ':'
		name = name.split('=')[0].strip()
		name = name.split(':')[0].strip()
		if name:
			args.append(name)
	return func_name, args


def _extract_bengali_text_from_instruction_cell(instruction_cell: str) -> str:
	if not instruction_cell:
		return ""
	# Split at 'Exammple:' or 'Example:' if present, keep the part before it as the Bengali instruction
	parts = re.split(r"\bExammple:|\bExample:", instruction_cell, maxsplit=1, flags=re.IGNORECASE)
	bengali = parts[0].strip()
	# Collapse internal whitespace nicely but preserve line breaks where meaningful
	return bengali


def _parse_test_list_cell(test_list_cell: str) -> List[str]:
	if not test_list_cell:
		return []
	s = test_list_cell.strip()
	# Strip surrounding triple quotes if present
	if s.startswith('"""') and s.endswith('"""') and len(s) >= 6:
		s = s[3:-3].strip()
	# Sometimes cells may be quoted as a whole
	if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
		s = s[1:-1].strip()
	# Unescape common CSV-escaped quotes
	s = s.replace('\\"', '"').replace("\\'", "'")
	# Ensure it looks like a Python list
	try:
		value = ast.literal_eval(s)
		if isinstance(value, list):
			return [str(x) for x in value]
		# If it's a string that looks like a list, try one more time
		if isinstance(value, str):
			value2 = ast.literal_eval(value)
			if isinstance(value2, list):
				return [str(x) for x in value2]
	except Exception:
		# Best-effort recovery: try to wrap with brackets if missing
		if not (s.startswith("[") and s.endswith("]")):
			candidate = f"[{s}]"
			try:
				value = ast.literal_eval(candidate)
				if isinstance(value, list):
					return [str(x) for x in value]
			except Exception:
				return []
	return []


def get_bengali_instructions(csv_path: str) -> List[Tuple[int, str]]:
	rows = _read_rows(csv_path)
	result: List[Tuple[int, str]] = []
	for row in rows:
		try:
			row_id = int(row.get("id", "").strip()) if row.get("id") else None
		except Exception:
			row_id = None
		bn_text = _extract_bengali_text_from_instruction_cell(row.get("instruction", ""))
		result.append((row_id if row_id is not None else -1, bn_text))
	return result


def get_function_names(csv_path: str) -> List[Tuple[int, str]]:
	rows = _read_rows(csv_path)
	result: List[Tuple[int, str]] = []
	for row in rows:
		try:
			row_id = int(row.get("id", "").strip()) if row.get("id") else None
		except Exception:
			row_id = None
		func_name = _extract_function_name_from_instruction_cell(row.get("instruction", ""))
		result.append((row_id if row_id is not None else -1, func_name))
	return result


def get_test_cases(csv_path: str) -> List[Tuple[int, List[str]]]:
	rows = _read_rows(csv_path)
	result: List[Tuple[int, List[str]]] = []
	for row in rows:
		try:
			row_id = int(row.get("id", "").strip()) if row.get("id") else None
		except Exception:
			row_id = None
		tests = _parse_test_list_cell(row.get("test_list", ""))
		result.append((row_id if row_id is not None else -1, tests))
	return result


def get_function_meta(csv_path: str) -> List[Dict[str, Any]]:
	"""Return per-row metadata: id, name, args, instruction_bn, tests"""
	rows = _read_rows(csv_path)
	items: List[Dict[str, Any]] = []
	for row in rows:
		try:
			row_id = int(row.get("id", "").strip()) if row.get("id") else None
		except Exception:
			row_id = None
		instruction_cell = row.get("instruction", "")
		name, args = _extract_signature_from_instruction_cell(instruction_cell)
		bn = _extract_bengali_text_from_instruction_cell(instruction_cell)
		tests = _parse_test_list_cell(row.get("test_list", ""))
		items.append({
			"id": row_id if row_id is not None else -1,
			"name": name,
			"args": args,
			"instruction_bn": bn,
			"tests": tests,
		})
	return items


def _print_sample(items: List[Any], limit: int = 3) -> None:
	for idx, item in enumerate(items[:limit], start=1):
		print(f"{idx}. {item}")


if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser(description="Extract Bengali instructions, function names, and test cases from CSV.")
	parser.add_argument("csv_path", help="Path to dev_v2.csv")
	parser.add_argument("--show", choices=["instructions", "functions", "tests", "all"], default="all")
	parser.add_argument("--limit", type=int, default=3, help="How many rows to print per section")
	args = parser.parse_args()

	if args.show in ("instructions", "all"):
		print("Bengali instructions (id, text):")
		_print_sample(get_bengali_instructions(args.csv_path), args.limit)
		print()

	if args.show in ("functions", "all"):
		print("Function names (id, name):")
		_print_sample(get_function_names(args.csv_path), args.limit)
		print()

	if args.show in ("tests", "all"):
		print("Test cases (id, list[str]):")
		_print_sample(get_test_cases(args.csv_path), args.limit)
		print()


