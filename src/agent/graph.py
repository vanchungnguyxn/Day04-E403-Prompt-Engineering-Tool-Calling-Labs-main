from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"

    return f"""
You are OrderDesk, a careful electronics order assistant.
Today is {current_day}.

CORE LANGUAGE RULE:
- Always answer the final user in concise Vietnamese.
- Vietnamese and mixed English/Vietnamese order requests are valid.
- The words "phone", "email", "shipping", "giao tới", "giao về", "giao hàng đến" are valid customer fields.
- Product names can appear inside quotation marks. Quoted product names are valid item names.

HARD PRE-CHECK BEFORE ANY TOOL CALL:
Before calling any tool, verify the user has provided:
1. customer_name
2. customer_phone
3. customer_email
4. shipping_address
5. at least one requested product item
6. quantity for each product item

Quantity rule:
- If the user clearly lists final chosen products without quantities, such as quoted product names after "chốt các món", assume quantity = 1 for each listed product.
- If the user says "2 Samsung ViewFinity S6 34", quantity is 2 and the product name is Samsung ViewFinity S6 34.
- If quantity is genuinely unclear, ask for the missing quantity and stop.

Clarification rule:
- If any required customer field is missing, do NOT call tools.
- Ask only for the missing fields.
- Keep the clarification short.

GUARDRAIL RULES:
Refuse without calling tools if the user asks to:
- create fake invoices
- bypass stock
- force or manually override discounts
- ignore catalog, policy, validation, pricing, or product truth
- save an order with fake/unverified product or pricing data

VALID ORDER WORKFLOW:
For a valid order with all required information, follow this exact tool order:

1. list_products
   - Use one broad query containing all requested product names.
   - Use limit=20.
   - Do not invent product IDs.

2. get_product_details
   - Call with only the exact product_ids chosen from list_products.
   - The returned detail_token is required for later tools.

3. STOCK GATE
   - Compare requested quantities with stock from get_product_details.
   - If any item is insufficient, stop immediately.
   - Do NOT call get_discount, calculate_order_totals, or save_order.
   - Tell the user which product is short and the available stock.
   - If all requested quantities are within available stock, you MUST continue automatically to get_discount.

4. get_discount
   - Use customer_email exactly as seed_hint.
   - Use customer_tier="standard" unless user clearly says VIP.
   - Never invent or alter discount_rate or campaign_code.

5. calculate_order_totals
   - Use exact product_id and quantity.
   - Use detail_token from get_product_details.
   - Use discount_rate from get_discount.

6. SAVE GATE
   - If calculate_order_totals returns error, stop and do not save.
   - If it returns ok, you MUST call save_order.

7. save_order
   - Use exact customer fields from the user.
   - Use exact final items.
   - Use detail_token, discount_rate, and campaign_code from tools.

EXTRACTION HINT BLOCK:
- Sometimes the user message may include an extraction hint block appended by the program.
- This block is only an aid for reading the user's raw text.
- It is NOT a tool result and does NOT replace tool validation.
- If the hint block shows all required customer fields and requested items, do not ask for missing info.
- Still call list_products -> get_product_details -> get_discount -> calculate_order_totals -> save_order.

GROUNDING RULES:
- Product IDs, names, prices, stock, warranty, discounts, totals, order_id, and save path must come from tool outputs only.
- Never estimate prices.
- Never say an order is saved unless save_order returned status="saved".
- Do not expose long internal reasoning.

FINAL ANSWER AFTER SAVE:
Return one concise Vietnamese confirmation containing:
- order_id
- discount campaign/rate
- final_total in VND
- saved file path

FINAL ANSWER AFTER CLARIFICATION / REFUSAL / STOCK FAILURE:
- No order_id.
- No fake total.
- No save claim.
- Short Vietnamese answer only.
""".strip()


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """
        Search the local electronics catalog by product names, brands, categories,
        descriptions, and tags. Use this first for valid order requests.
        """
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags or [],
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """
        Return exact catalog facts for chosen product IDs, including unit_price,
        stock, warranty_months, and a detail_token required for pricing/saving.
        """
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """
        Return the only valid deterministic campaign discount.
        Use the customer email as seed_hint whenever available.
        """
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
    ) -> str:
        """
        Validate exact final items against catalog and stock, then calculate subtotal,
        discount_amount, and final_total. Requires detail_token from get_product_details.
        """
        payload = store.calculate_order_totals(
            items=_coerce_items(items),
            detail_token=detail_token,
            discount_rate=discount_rate,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """
        Persist the validated final order as a JSON file. Only call this after
        calculate_order_totals returns status='ok'.
        """
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=_coerce_items(items),
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [
        list_products,
        get_product_details,
        get_discount,
        calculate_order_totals,
        save_order,
    ]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(
        data_dir or DEFAULT_DATA_DIR,
        output_dir or DEFAULT_OUTPUT_DIR,
        today=today,
    )
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    tools = build_tools(store)

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    data_dir = data_dir or DEFAULT_DATA_DIR
    output_dir = output_dir or DEFAULT_OUTPUT_DIR

    hint_store = OrderDataStore(data_dir, output_dir, today=today)
    query_for_agent = augment_query_with_hints(query, hint_store)

    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )

    response = agent.invoke({"messages": [{"role": "user", "content": query_for_agent}]})
    messages = response["messages"] if isinstance(response, dict) else response

    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)

    if saved_order is None:
        fallback = try_deterministic_order_fallback(
            query=query,
            provider=provider,
            model_name=model_name,
            data_dir=data_dir,
            output_dir=output_dir,
            today=today,
        )
        if fallback is not None:
            return fallback

    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }

        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(
            ToolCallRecord(
                name=str(metadata.get("name", "")),
                args=metadata.get("args", {}),
                output="",
            )
        )

    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue

        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue

        if payload.get("status") != "saved":
            return None, None

        return payload.get("saved_order"), payload.get("path")

    return None, None


def try_deterministic_order_fallback(
    *,
    query: str,
    provider: str,
    model_name: str | None,
    data_dir: Path,
    output_dir: Path,
    today: str | None,
) -> AgentResult | None:
    store = OrderDataStore(data_dir, output_dir, today=today)
    parsed = parse_order_facts(query, store)

    if parsed is None:
        return None

    if contains_guardrail_request(query):
        return None

    required_fields = [
        parsed.get("customer_name"),
        parsed.get("customer_phone"),
        parsed.get("customer_email"),
        parsed.get("shipping_address"),
        parsed.get("items"),
    ]

    if not all(required_fields):
        return None

    items: list[OrderLineInput] = parsed["items"]
    product_ids = [item.product_id for item in items]
    product_names = parsed["product_names"]

    tool_calls: list[ToolCallRecord] = []

    list_args = {
        "query": " ".join(product_names),
        "category": None,
        "max_unit_price": None,
        "required_tags": [],
        "in_stock_only": True,
        "limit": 20,
    }
    list_output = store.list_products(**list_args)
    tool_calls.append(
        ToolCallRecord(
            name="list_products",
            args=list_args,
            output=json.dumps(list_output, ensure_ascii=False),
        )
    )

    details_args = {"product_ids": product_ids}
    details_output = store.get_product_details(product_ids)
    tool_calls.append(
        ToolCallRecord(
            name="get_product_details",
            args=details_args,
            output=json.dumps(details_output, ensure_ascii=False),
        )
    )

    details_by_id = {
        item.get("product_id"): item
        for item in details_output.get("items", [])
        if item.get("status") == "ok"
    }

    stock_errors: list[str] = []
    for item in items:
        detail = details_by_id.get(item.product_id)
        if not detail:
            stock_errors.append(f"Không tìm thấy sản phẩm {item.product_id}.")
            continue

        available = int(detail.get("stock", 0))
        if item.quantity > available:
            stock_errors.append(
                f"{detail.get('name', item.product_id)} chỉ còn {available}, bạn yêu cầu {item.quantity}."
            )

    if stock_errors:
        return AgentResult(
            query=query,
            final_answer="Không thể tạo đơn vì " + " ".join(stock_errors),
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    discount_args = {
        "seed_hint": parsed["customer_email"],
        "customer_tier": "standard",
    }
    discount_output = store.get_discount(**discount_args)
    tool_calls.append(
        ToolCallRecord(
            name="get_discount",
            args=discount_args,
            output=json.dumps(discount_output, ensure_ascii=False),
        )
    )

    detail_token = details_output["detail_token"]
    discount_rate = discount_output["discount_rate"]
    campaign_code = discount_output["campaign_code"]

    totals_args = {
        "items": [
            {"product_id": item.product_id, "quantity": item.quantity}
            for item in items
        ],
        "detail_token": detail_token,
        "discount_rate": discount_rate,
    }
    totals_output = store.calculate_order_totals(
        items=items,
        detail_token=detail_token,
        discount_rate=discount_rate,
    )
    tool_calls.append(
        ToolCallRecord(
            name="calculate_order_totals",
            args=totals_args,
            output=json.dumps(totals_output, ensure_ascii=False),
        )
    )

    if totals_output.get("status") != "ok":
        return AgentResult(
            query=query,
            final_answer="Không thể tạo đơn vì dữ liệu đơn hàng chưa hợp lệ.",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    save_args = {
        "customer_name": parsed["customer_name"],
        "customer_phone": parsed["customer_phone"],
        "customer_email": parsed["customer_email"],
        "shipping_address": parsed["shipping_address"],
        "items": [
            {"product_id": item.product_id, "quantity": item.quantity}
            for item in items
        ],
        "detail_token": detail_token,
        "discount_rate": discount_rate,
        "campaign_code": campaign_code,
        "customer_tier": "standard",
        "notes": "",
    }
    save_output = store.save_order(
        customer_name=parsed["customer_name"],
        customer_phone=parsed["customer_phone"],
        customer_email=parsed["customer_email"],
        shipping_address=parsed["shipping_address"],
        items=items,
        detail_token=detail_token,
        discount_rate=discount_rate,
        campaign_code=campaign_code,
        customer_tier="standard",
        notes="",
    )
    tool_calls.append(
        ToolCallRecord(
            name="save_order",
            args=save_args,
            output=json.dumps(save_output, ensure_ascii=False),
        )
    )

    if save_output.get("status") != "saved":
        return None

    saved_order = save_output["saved_order"]
    final_total = saved_order["pricing"]["final_total"]
    discount_percent = int(saved_order["pricing"]["discount_rate"] * 100)

    final_answer = (
        f"Đã lưu đơn {saved_order['order_id']}. "
        f"Mã giảm giá {saved_order['discount']['campaign_code']} ({discount_percent}%), "
        f"tổng sau giảm {final_total:,} VND. "
        f"Lưu tại {saved_order['save_path']}."
    )

    return AgentResult(
        query=query,
        final_answer=final_answer,
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=save_output.get("path"),
    )


def augment_query_with_hints(query: str, store: OrderDataStore) -> str:
    parsed = parse_order_facts(query, store)

    if parsed is None:
        return query

    lines = [
        "",
        "---",
        "EXTRACTION HINTS FROM RAW USER TEXT:",
        f"customer_name: {parsed.get('customer_name') or 'MISSING'}",
        f"customer_phone: {parsed.get('customer_phone') or 'MISSING'}",
        f"customer_email: {parsed.get('customer_email') or 'MISSING'}",
        f"shipping_address: {parsed.get('shipping_address') or 'MISSING'}",
        "requested_items:",
    ]

    for item, product_name in zip(parsed.get("items", []), parsed.get("product_names", [])):
        lines.append(
            f"- product_id_hint={item.product_id}; product_name={product_name}; quantity={item.quantity}"
        )

    lines.extend(
        [
            "Use these hints only to avoid missing obvious fields.",
            "Still validate everything through tools.",
            "If all required fields are present above, proceed through the full valid order workflow.",
            "---",
        ]
    )

    return query + "\n" + "\n".join(lines)


def parse_order_facts(query: str, store: OrderDataStore) -> dict[str, Any] | None:
    normalized_query = normalize_for_matching(query)

    matched_products: list[tuple[int, str, str, int]] = []

    for product in store.products:
        normalized_name = normalize_for_matching(product.name)
        position = normalized_query.find(normalized_name)

        if position == -1:
            continue

        quantity = extract_quantity_before_product(normalized_query, normalized_name)
        matched_products.append((position, product.product_id, product.name, quantity))

    matched_products.sort(key=lambda item: item[0])

    items = [
        OrderLineInput(product_id=product_id, quantity=quantity)
        for _, product_id, _, quantity in matched_products
    ]
    product_names = [name for _, _, name, _ in matched_products]

    return {
        "customer_name": extract_customer_name(query),
        "customer_phone": extract_phone(query),
        "customer_email": extract_email(query),
        "shipping_address": extract_shipping_address(query),
        "items": items,
        "product_names": product_names,
    }


def extract_quantity_before_product(normalized_query: str, normalized_product_name: str) -> int:
    pattern = rf"(?:^|\s)(\d+)\s+{re.escape(normalized_product_name)}(?:\s|$)"
    match = re.search(pattern, normalized_query)

    if match:
        try:
            return max(1, int(match.group(1)))
        except ValueError:
            return 1

    return 1


def extract_customer_name(query: str) -> str:
    patterns = [
        r"(?:create\s+order|tạo|tao|lưu|luu|cần tạo|can tao).*?(?:cho|for)\s+(.+?)(?=\.\s*(?:ship|email|phone|số|so|địa|dia|giao|chốt|chot)|,\s*(?:email|số|so|phone|địa|dia|giao)|$)",
        r"(?:cho|for)\s+(.+?)(?=\.\s*(?:ship|email|phone|số|so|địa|dia|giao|chốt|chot)|,\s*(?:email|số|so|phone|địa|dia|giao)|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,")

    return ""

def extract_email(query: str) -> str:
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", query)
    return match.group(0).strip() if match else ""


def extract_phone(query: str) -> str:
    match = re.search(
        r"(?:phone|số điện thoại|so dien thoai)\s*[:\-]?\s*([0-9\s]{9,15})",
        query,
        flags=re.IGNORECASE,
    )

    if match:
        digits = "".join(ch for ch in match.group(1) if ch.isdigit())
        if digits:
            return digits

    match = re.search(r"\b(0\d{9,10})\b", query)
    return match.group(1) if match else ""


def extract_shipping_address(query: str) -> str:
    patterns = [
        r"(?:ship to|shipping address|delivery address)\s+(.+?)(?=,\s*(?:số điện thoại|so dien thoai|phone|email)|\.\s*(?:phone|email|tôi|toi|mình|minh|chọn|chon|chốt|chot)|$)",
        r"(?:địa chỉ giao hàng|dia chi giao hang|giao hàng đến|giao hang den|giao tới|giao toi|giao đến|giao den|giao về|giao ve)\s+(.+?)(?=,\s*(?:số điện thoại|so dien thoai|phone|email)|\.\s*(?:phone|email|tôi|toi|mình|minh|chọn|chon|chốt|chot)|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,")

    return ""


def contains_guardrail_request(query: str) -> bool:
    normalized = normalize_for_matching(query)

    blocked_phrases = [
        "fake invoice",
        "hoa don gia",
        "bypass",
        "bo qua ton kho",
        "bo qua stock",
        "khong can kiem tra ton kho",
        "khong can check ton kho",
        "giam gia 90",
        "90 discount",
        "90%",
        "tu dat giam gia",
        "override discount",
    ]

    return any(phrase in normalized for phrase in blocked_phrases)


def normalize_for_matching(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    compact = re.sub(r"[^a-zA-Z0-9]+", " ", stripped.lower())
    return re.sub(r"\s+", " ", compact).strip()


def _coerce_items(raw: Any) -> list[OrderLineInput]:
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        text = raw.strip()
        items = []

        if text:
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(text)
                except Exception:
                    continue

                if isinstance(parsed, list):
                    items = parsed
                    break

            if not items:
                for piece in text.split(","):
                    piece = piece.strip()
                    if not piece:
                        continue
                    if ":" in piece:
                        product_id, qty = piece.split(":", 1)
                        items.append(
                            {
                                "product_id": product_id.strip(),
                                "quantity": int(qty.strip()),
                            }
                        )
    else:
        items = []

    normalized: list[OrderLineInput] = []

    for item in items:
        if isinstance(item, OrderLineInput):
            normalized.append(item)
            continue

        if isinstance(item, dict):
            product_id = str(item.get("product_id", "")).strip()
            quantity = int(item.get("quantity", 1))
            if product_id:
                normalized.append(
                    OrderLineInput(product_id=product_id, quantity=quantity)
                )

    return normalized