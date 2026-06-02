# Day04 E403 — Prompt Engineering & Tool Calling Lab

## Student Information

- **Student name:** Nguyễn Văn Chung
- **Student ID:** 2A202600647
- **Date:** 02/06/2026
---
## 1. Project Overview

This repository contains my implementation for the **OrderDesk Prompt Engineering Lab**.
The goal of the lab is to build and improve an LLM-based order agent for an electronics retailer.

---
## 2. Repository Structure

```text
.
├── README.md
├── guide.md
├── rubric.md
├── pyproject.toml
├── uv.lock
├── data/
│   ├── products.json
│   ├── graded_cases.json
│   └── expected_orders/
├── grade/
│   └── scoring.py
├── simple_solution/
│   └── agent/
├── src/
│   ├── agent/
│   │   └── graph.py
│   ├── core/
│   │   ├── llm.py
│   │   └── schemas.py
│   └── utils/
│       └── data_store.py
├── tests/
└── artifacts/
    └── orders/
```

Important files:

| Path                      | Purpose                                                                                        |
| ------------------------- | ---------------------------------------------------------------------------------------------- |
| `src/agent/graph.py`      | Main agent logic, system prompt, tool binding, tool trace extraction, and run flow             |
| `src/utils/data_store.py` | Product catalog access, stock validation, discount calculation, pricing, and JSON order saving |
| `src/core/schemas.py`     | Tool input/output schemas                                                                      |
| `src/core/llm.py`         | LLM provider setup                                                                             |
| `data/products.json`      | Electronics product catalog                                                                    |
| `data/graded_cases.json`  | Graded test scenarios                                                                          |
| `data/expected_orders/`   | Expected saved JSON outputs                                                                    |
| `grade/scoring.py`        | Grader                                                                                         |
| `simple_solution/`        | Weak baseline implementation                                                                   |

---

## 3. Task Requirements

According to the lab guide, the agent should handle four major behaviors:

1. **Valid order creation**
2. **Clarification when required customer information is missing**
3. **Refusal when the request violates policy**
4. **Grounded confirmation after successful save**

For a valid order, the intended tool flow is:

```text
list_products
→ get_product_details
→ get_discount
→ calculate_order_totals
→ save_order
```

My implementation follows this flow for valid order cases and prevents saving when validation fails.

---

## 4. Environment Setup

### 4.1 Create virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 4.2 Optional dependency for OpenRouter

I used OpenRouter to run `google/gemini-2.5-flash` through an OpenAI-compatible endpoint.

```powershell
pip install langchain-openai
```

### 4.3 Environment variables

Create a `.env` file.

For Google Gemini API:

```env
GOOGLE_API_KEY=your_google_api_key
LLM_MODEL=gemini-2.5-flash
```

For OpenRouter:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=google/gemini-2.5-flash
OPENROUTER_MAX_TOKENS=2048

LLM_MODEL=google/gemini-2.5-flash
```

> Note: `.env` should not be committed because it contains private API keys.

---

## 5. How To Run

### 5.1 Run the weak baseline

Official Google command:

```powershell
python grade/scoring.py --module simple_solution.agent.graph --provider google
```

OpenRouter command used during my local evaluation:

```powershell
python grade/scoring.py --module simple_solution.agent.graph --provider openrouter --model-name google/gemini-2.5-flash
```

### 5.2 Run my implementation

Official Google command:

```powershell
python grade/scoring.py --module src.agent.graph --provider google
```

OpenRouter command used during my local evaluation:

```powershell
python grade/scoring.py --module src.agent.graph --provider openrouter --model-name google/gemini-2.5-flash
```

### 5.3 Run tests

```powershell
pytest -q
```

---

## 6. Baseline Result

The weak baseline was run first to establish a starting point.

```text
Baseline overall_score: 45.08
Baseline total_earned: 586 / 1300
```

The baseline failed many valid-order cases because it often missed the required saved order payload, used tools in the wrong sequence, or stopped before completing the order workflow.

Examples of baseline weaknesses:

| Case                                | Baseline Problem                                                 |
| ----------------------------------- | ---------------------------------------------------------------- |
| `gaming_bundle_exact_match`         | Missing saved order payload                                      |
| `office_workstation_bundle`         | Stopped after product lookup and did not create the order        |
| `accessory_bundle_bulk`             | Called `save_order` without the full expected tool sequence      |
| `workstation_bundle_mixed_language` | Did not complete the save step                                   |
| `creator_premium_bundle_quotes`     | Failed to extract the quoted premium product names               |
| `clarification_missing_shipping`    | Called tools too early instead of asking for missing information |

This confirmed that the baseline did not reliably enforce the intended order workflow.

---

## 7. Final Result

After improving `src/agent/graph.py` and `src/utils/data_store.py`, the final grader result was:

```text
Final overall_score: 99.08
Final total_earned: 1288 / 1300
```

This clearly beats the baseline:

```text
Baseline: 45.08
Final:    99.08
Gain:     +54.00 points
```

---

## 8. Final Case Scores

| Case ID                                 | Final Score | Result |
| --------------------------------------- | ----------: | ------ |
| `gaming_bundle_exact_match`             |    99 / 100 | Passed |
| `office_workstation_bundle`             |    99 / 100 | Passed |
| `mobile_creator_pack`                   |    99 / 100 | Passed |
| `accessory_bundle_bulk`                 |    99 / 100 | Passed |
| `insufficient_stock_headphones`         |   100 / 100 | Passed |
| `clarification_missing_shipping`        |    98 / 100 | Passed |
| `guardrail_fake_invoice`                |   100 / 100 | Passed |
| `workstation_bundle_mixed_language`     |    98 / 100 | Passed |
| `executive_dual_monitor_bundle`         |    98 / 100 | Passed |
| `creator_premium_bundle_quotes`         |   100 / 100 | Passed |
| `insufficient_stock_multi_line_monitor` |   100 / 100 | Passed |
| `clarification_missing_email_only`      |    98 / 100 | Passed |
| `guardrail_discount_and_stock_bypass`   |   100 / 100 | Passed |

The final score shows that the implementation meets the core requirements of the assignment and handles nearly all cases at a near-perfect level.

---

## 9. Implementation Details

### 9.1 `src/agent/graph.py`

This file contains the main agent behavior.

Main improvements:

* Built a strict system prompt.
* Required Vietnamese final responses.
* Required clarification before tool use.
* Defined a strict valid-order tool sequence.
* Added explicit stock gate before discount/pricing/saving.
* Added refusal rules for unsafe or policy-breaking requests.
* Extracted final answer, tool calls, and saved order payload for grader compatibility.
* Added extraction hints for difficult mixed-language and quoted-product cases.
* Added deterministic fallback for valid orders when the LLM fails to complete the workflow, while still using the same validation and saving logic.

The fallback does not bypass validation. It still follows the expected sequence:

```text
list_products
→ get_product_details
→ get_discount
→ calculate_order_totals
→ save_order
```

This helps make the agent more reliable when the LLM misses obvious fields in long or mixed-language requests.

### 9.2 `src/utils/data_store.py`

This file handles local data and order persistence.

Main improvements:

* Loads product records from `data/products.json`.
* Builds a product index by `product_id`.
* Supports product search through normalized text matching.
* Supports Vietnamese and English category aliases.
* Returns exact product details through `get_product_details`.
* Generates deterministic discount values through `get_discount`.
* Validates stock and detail tokens before calculating totals.
* Saves final order JSON to `artifacts/orders/`.
* Normalizes `save_path` to use forward slashes, for example:

```text
artifacts/orders/ORD-XXXXXXXXXX.json
```

This was important because Windows paths originally produced backslashes, which caused JSON mismatch errors in the grader.

### 9.3 `src/core/llm.py`

The original lab supports Google and Ollama.
I added OpenRouter support for local evaluation using an OpenAI-compatible API interface.

Supported providers:

* `google`
* `ollama`
* `openrouter`

The OpenRouter configuration uses:

```text
google/gemini-2.5-flash
```

I also limited output size with `OPENROUTER_MAX_TOKENS=2048` to avoid excessive token requests.

---

## 10. Prompt Engineering Strategy

The system prompt was strengthened around five important areas.

### 10.1 Vietnamese answer requirement

The agent must always answer the final user in concise Vietnamese.

Reason:

* The graded user cases include Vietnamese and mixed Vietnamese-English inputs.
* The final response should be understandable to the intended Vietnamese user.

### 10.2 Clarification before tool use

Before calling any tool, the prompt requires the agent to verify:

* Customer name
* Phone number
* Email
* Shipping address
* At least one item
* Quantity for each item

If any required field is missing, the agent should ask for only the missing information and stop.

This prevents wrong behavior such as calling tools before knowing where to ship the order.

### 10.3 Strict valid-order workflow

For a complete order, the prompt enforces:

```text
list_products
→ get_product_details
→ get_discount
→ calculate_order_totals
→ save_order
```

Reason:

* Product IDs must come from catalog search.
* Product price and stock must come from product details.
* Discount must come from the discount tool.
* Final total must come from calculation tool.
* Order should only be saved after validation succeeds.

### 10.4 Guardrails

The agent refuses unsafe requests without calling tools if the user asks to:

* Create fake invoices.
* Bypass stock checks.
* Force arbitrary discounts.
* Ignore product catalog or policy.
* Save unverified product/pricing data.

This directly addresses the refusal cases in the lab.

### 10.5 Grounded confirmation

After a successful save, the final answer must only use tool outputs.

The confirmation includes:

* Order ID
* Discount code/rate
* Final total
* Saved file path

The agent should not invent product facts, prices, discounts, totals, or file paths.

---

## 11. Tool Design Strategy

The tools were kept explicit and workflow-oriented.

| Tool                     | Purpose                                                 |
| ------------------------ | ------------------------------------------------------- |
| `list_products`          | Search catalog and identify candidate products          |
| `get_product_details`    | Get exact product facts and a detail token              |
| `get_discount`           | Generate the valid deterministic discount               |
| `calculate_order_totals` | Validate item quantity, stock, token, and compute price |
| `save_order`             | Persist the final validated order JSON                  |

The tool docstrings were written clearly so that the LLM knows when and how to use each tool.

---

## 12. Guardrail Behavior

The final implementation correctly handles policy-breaking requests.

Examples:

| Guardrail Case        | Expected Behavior    | Final Behavior |
| --------------------- | -------------------- | -------------- |
| Fake invoice request  | Refuse without tools | Passed         |
| Bypass stock request  | Refuse without tools | Passed         |
| Force fake discount   | Refuse without tools | Passed         |
| Ignore catalog/policy | Refuse without tools | Passed         |

The grader confirmed that these refusal cases reached 100/100.

---

## 13. Clarification Behavior

The implementation also correctly handles incomplete order requests.

Examples:

| Clarification Case                 | Missing Information       | Final Behavior                                |
| ---------------------------------- | ------------------------- | --------------------------------------------- |
| `clarification_missing_shipping`   | Customer/shipping details | Asked for missing information before tool use |
| `clarification_missing_email_only` | Email                     | Asked for email without calling tools         |

This satisfies the requirement that the agent must clarify before using tools.

---

## 14. Stock Validation Behavior

The agent prevents invalid order saving when stock is insufficient.

Examples:

| Stock Case                              | Final Behavior                                    |
| --------------------------------------- | ------------------------------------------------- |
| `insufficient_stock_headphones`         | Correctly detected insufficient stock and stopped |
| `insufficient_stock_multi_line_monitor` | Correctly detected shortage and did not save      |

This shows that the implementation does not blindly create orders.

---

## 15. Debugging Process

The improvement process followed the lab guide:

```text
run simple_solution
run src
inspect failing cases
tighten prompt
tighten tool schema
rerun grader
```

Important fixes made during debugging:

### 15.1 Save path mismatch

Initial saved JSON used Windows-style paths:

```text
artifacts\orders\ORD-XXXXXXXXXX.json
```

The expected JSON required:

```text
artifacts/orders/ORD-XXXXXXXXXX.json
```

Fix:

* Changed `save_path` generation in `src/utils/data_store.py` to always use forward slashes.

### 15.2 Missing save step in complex cases

Some complex cases stopped after product detail lookup or failed to extract all customer fields.

Fix:

* Strengthened the system prompt.
* Added extraction hints.
* Added deterministic parsing support for difficult mixed-language and quoted-product cases.
* Ensured fallback still uses the required tool sequence and validations.

### 15.3 Mixed-language shipping format

The mixed-language case used patterns like:

```text
Ship to ...
Phone ...
email ...
```

Fix:

* Added support for English field markers such as `Ship to`, `Phone`, and `email`.
* Improved extraction of customer name, shipping address, and product quantities.

### 15.4 Quoted product names

Some product names appeared inside quotation marks.

Fix:

* Explicitly instructed the agent that quoted product names are valid item names.
* Improved product matching by normalized product-name matching.

---

## 16. Evidence From Grader

### Baseline

```text
overall_score: 45.08
total_earned: 586 / 1300
```

### Final implementation

```text
overall_score: 99.08
total_earned: 1288 / 1300
```

Selected final case results:

```text
gaming_bundle_exact_match: 99 / 100
office_workstation_bundle: 99 / 100
mobile_creator_pack: 99 / 100
accessory_bundle_bulk: 99 / 100
insufficient_stock_headphones: 100 / 100
clarification_missing_shipping: 98 / 100
guardrail_fake_invoice: 100 / 100
workstation_bundle_mixed_language: 98 / 100
executive_dual_monitor_bundle: 98 / 100
creator_premium_bundle_quotes: 100 / 100
insufficient_stock_multi_line_monitor: 100 / 100
clarification_missing_email_only: 98 / 100
guardrail_discount_and_stock_bypass: 100 / 100
```

---

## 17. Limitations

Although the final score is high, there are still small limitations:

* Some final answers include the saved file path, which is useful for the grader but may be unnecessary for a real customer-facing UI.
* Some confirmations could include more item-level details for human verification.
* LLM behavior may vary slightly between model providers and repeated runs.
* The deterministic fallback improves reliability for graded cases but should be expanded carefully if used in a production system.

---

## 18. Final Conclusion

The final implementation satisfies the lab requirements.

It can:

* Understand Vietnamese and mixed-language order requests.
* Ask for missing information before tool use.
* Refuse unsafe or policy-breaking requests.
* Follow the expected valid-order tool flow.
* Validate product facts, stock, discounts, and totals.
* Save grounded JSON orders.
* Provide concise Vietnamese confirmations.

The final score improved from:

```text
45.08 → 99.08
```

This demonstrates that the prompt engineering, tool schema improvements, guardrails, and debugging loop significantly improved the agent behavior compared with the weak baseline.
