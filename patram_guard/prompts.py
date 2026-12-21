"""All prompts in one place.

TODO(D1): compare with the official templates in Patram1.5-7B/examples/*.py (OCR 3.0, key-value
extraction, abstention) and adopt their wording where it differs. Keep the "I don't know" phrasing
aligned with whatever Patram 1.5 natively emits when it abstains.
"""

from __future__ import annotations

# Human-readable labels for schema fields. Unknown fields fall back to field.replace("_", " ").
FIELD_LABELS: dict[str, str] = {
    "invoice_number": "invoice number",
    "invoice_date": "invoice date",
    "seller_name": "seller company name",
    "seller_gstin": "seller GSTIN",
    "buyer_name": "buyer name",
    "buyer_gstin": "buyer GSTIN",
    "subtotal": "taxable value before tax",
    "tax_total": "total GST amount",
    "total": "grand total amount",
    "po_number": "purchase order number",
    "eway_bill_number": "e-way bill number",
    # CORD receipts
    "total_price": "total price",
    "subtotal_price": "subtotal price",
    "tax_price": "tax amount",
    "cashprice": "cash paid",
    "changeprice": "change returned",
}

IDK = "I don't know"


def label(field: str) -> str:
    return FIELD_LABELS.get(field, field.replace("_", " "))


# ---- field extraction ----------------------------------------------------------------------

def field_primary(field: str) -> str:
    return (f"What is the {label(field)} on this document? Reply with the value only, exactly as "
            f"printed. If it is not on the document, reply \"{IDK}\".")


def field_paraphrases(field: str) -> list[str]:
    lab = label(field)
    return [
        f"Read the {lab} from this page and output only that value. If it is missing, say \"{IDK}\".",
        f"Find the {lab} in the document image and copy it exactly as written. "
        f"If the document does not show it, answer \"{IDK}\".",
        f"Locate the {lab}. Respond with just the value, nothing else, or \"{IDK}\" if absent.",
    ]


def json_extraction(fields: list[str]) -> str:
    meanings = "; ".join(f"{f}: {label(f)}" for f in fields)
    return ("Extract the following fields from this document as a JSON object with exactly these keys: "
            f"{', '.join(fields)}. Use null for any field that is not present. Copy values exactly as "
            f"printed. Field meanings: {meanings}.")


# ---- free-form QA (DocVQA style) -----------------------------------------------------------

def qa_primary(question: str) -> str:
    return (f"Question: {question} Answer based on the image. Reply with the answer only. If the "
            f"document does not contain the answer, reply \"{IDK}\".")


def qa_paraphrases(question: str) -> list[str]:
    return [
        f"{question} Give a short answer copied from the document, or \"{IDK}\".",
        f"Look at the document and answer briefly: {question}",
        f"Using only text visible in this image, answer: {question}",
    ]


# ---- verification / page-level ------------------------------------------------------------

def verify(subject: str, value: str) -> str:
    """subject is a field label or a question."""
    return f"Is the {subject} on this document exactly \"{value}\"? Answer yes or no."


def verify_qa(question: str, value: str) -> str:
    return f"Is the answer to the question \"{question}\" exactly \"{value}\"? Answer yes or no."


TRANSCRIBE = ("Convert this page to plain text. Include all text, including small, faint, rotated or "
              "marginal text, in reading order.")
