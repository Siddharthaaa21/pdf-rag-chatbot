"""Generate a sample multi-page PDF document for local testing and demo recording."""

from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("—", "-")
        .replace("–", "-")
    )


def build_multi_page_pdf(pages: list[tuple[str, list[str]]]) -> bytes:
    """Build a minimal multi-page PDF containing selectable text on each page."""
    objects: list[str | bytes] = []

    def add_obj(val: str | bytes) -> int:
        objects.append(val)
        return len(objects)

    catalog_id = add_obj("")
    pages_id = add_obj("")
    font_regular = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    font_bold = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

    page_ids: list[int] = []
    for title, paragraphs in pages:
        cmds: list[str] = []
        y = 740.0
        cmds.append(f"BT /F2 15 Tf 50 {y:.1f} Td ({_escape_pdf_text(title)}) Tj ET")
        y -= 28.0

        for para in paragraphs:
            cmds.append(f"BT /F1 10.5 Tf 50 {y:.1f} Td ({_escape_pdf_text(para)}) Tj ET")
            y -= 18.0
            if para == "":
                y -= 6.0

        stream_bytes = "\n".join(cmds).encode("latin1")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin1")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> >>"
        )
        page_ids.append(page_id)

    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>"
    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>"

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("latin1"))
        out.extend(obj.encode("latin1") if isinstance(obj, str) else obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin1"
        )
    )
    return bytes(out)


SAMPLE_PAGES: list[tuple[str, list[str]]] = [
    (
        "Northstar Cloud Engineering Handbook (Page 1)",
        [
            "1. Working Hours & Remote Collaboration",
            "Core collaboration hours are 10:00 AM to 4:00 PM IST Monday through Friday.",
            "Engineers receive an annual home-office and learning stipend of $1,200 per year.",
            "All pull requests require at least one peer approval and green CI tests before merging.",
            "",
            "2. Time Off & Leave Policy",
            "Full-time team members receive 24 days of paid annual leave plus 12 public holidays.",
            "Parental leave covers 16 weeks fully paid for primary caregivers and 6 weeks for secondary.",
        ],
    ),
    (
        "Northstar Security & AI Usage Guidelines (Page 2)",
        [
            "3. Secrets & Cloud Access Policy",
            "API keys and database credentials must never be committed to Git repositories.",
            "Secrets are rotated every 90 days using AWS Secrets Manager or environment vaults.",
            "Production deployments require two-factor authentication and staging dry-runs.",
            "",
            "4. Internal AI & RAG System Standards",
            "Customer-facing RAG assistants must cite exact source document chunks and page numbers.",
            "When retrieved evidence is insufficient, chatbots must refuse rather than guess answers.",
            "Approved vector indexes use 800-character chunks with 150-character overlap for recall.",
        ],
    ),
]


if __name__ == "__main__":
    output_path = Path(__file__).parent / "company_handbook.pdf"
    output_path.write_bytes(build_multi_page_pdf(SAMPLE_PAGES))
    print(f"Generated {output_path} ({output_path.stat().st_size} bytes)")
