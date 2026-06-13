### Overview
Pipeline to generate Python solutions, retry failures, synthesize similar tests, and evaluate combined tests.

### Requirements
- Python 3.9+
- Packages:
  - openai
  - tqdm
  - pandas

Install:
```bash
pip install openai tqdm pandas
```

### 1) Generate code and test
Runs GPT-5 to generate code per CSV row and executes built-in tests.
```bash
python generate_and_test.py \
  --csv_path dev_v2.csv \
  --model gpt-5 \
  --max 10 \
  --out generated_code.json
```
- Output: `generated_code.json` with `[ { id, response, failed } ]`.
- Use `--dry_run` to only print prompts.

### 2) Retry only failed IDs
Regenerates only the IDs marked `failed: true`, tries up to 2 attempts, merges results.
```bash
python retry_failed.py \
  --csv_path dev_v2.csv \
  --input generated_code.json \
  --out retry_results.json
```
- Output: `retry_results.json` with all IDs preserved; retried IDs replaced.

### 3) Generate similar tests
Produces N similar pytest-style asserts per row using OpenAI, with first original test as style and (optionally) code from retries for context.
```bash
python generate_similar_tests.py \
  --csv_path dev_v2.csv \
  --retry_input retry_results.json \
  --model gpt-5 \
  --max 10 \
  --out generated_similar_tests.json
```
- Uses OpenAI (`model` is respected); provide your API key via CLI or env.
- Filters tests via AST and deduplicates; logs generated vs selected counts.

### 4) Combine and evaluate
Combines original tests with generated tests and executes against the retried code.
```bash
python combine_and_test.py \
  --csv_path dev_v2.csv \
  --retry_input retry_results.json \
  --generated_tests generated_similar_tests.json \
  --out combined_test_results.json
```
- Output per id: `id`, `response` (code), `passed`, `failed`, `total`, and detailed `results` with errors.

### Keys and configuration
- Prefer environment vars for secrets:
  - `OPENAI_API_KEY` for OpenAI usage in other scripts
- Do not hard-code API keys in source. Pass via CLI flags or env.

### Common flags
- `--max`: number of CSV rows to process
- `--dry_run`: preview prompts without network calls or file writes (where supported)


