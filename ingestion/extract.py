import time
from pathlib import Path
import fitz
import json

from ingestion.config import (
    RAW_PDF_DIR,
    PAGE_IMAGE_DIR,
    EXTRACTED_TEXT_DIR,
    PDF_CORPUS,
    PAGE_IMAGE_ZOOM,
    PAGES_JSON,
)

from ingestion.models import PageRecord

def _ensure_dir(path: Path) -> None:
    """Create a directory (and parents) if it doen't exist. No-op if it does."""
    path.mkdir(parents=True,exist_ok=True)

def _doc_stem(pdf_filename: str)-> str:
    """'nvidia_fy24.pdf' -> 'nvidia_fy24'. Used to name output subfolders."""
    return Path(pdf_filename).stem

def extract_pdf(pdf_filename: str,fiscal_year: str) -> list[PageRecord]:
    """Extract every page from one PDF.
    
    Args:
        pdf_filename:   filename (not full path), e.g. 'nvidia_fy24.pdf'.
                        Must exist in RAW_PDF_DIR.    
        fiscal_year:    label to attach to every page record, e.g. 'FY2024'.

    Returns:
        List of PageRecord, one per page. 
    """
    pdf_path = RAW_PDF_DIR/pdf_filename
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    stem = _doc_stem(pdf_filename)
    image_out_dir = PAGE_IMAGE_DIR/ stem
    text_out_dir = EXTRACTED_TEXT_DIR/ stem
    _ensure_dir(image_out_dir)
    _ensure_dir(text_out_dir)

    doc = fitz.open(pdf_path)
    zoom_matrix = fitz.Matrix(PAGE_IMAGE_ZOOM,PAGE_IMAGE_ZOOM)
    records : list[PageRecord] = []

    for idx, page in enumerate(doc):
        page_number = idx + 1
        img_filename = f"page_{page_number:03d}.png"
        txt_filename = f"page_{page_number:03d}.txt"

        img_path = image_out_dir/ img_filename
        txt_path = text_out_dir/ txt_filename

        page_text = page.get_text("text")

        pixmap = page.get_pixmap(matrix=zoom_matrix)
        pixmap.save(str(img_path))

        txt_path.write_text(page_text, encoding="utf-8")

        record = PageRecord(
            source_doc=pdf_filename,
            fiscal_year=fiscal_year,
            page_number=page_number,
            text = page_text,
            image_path=f"page_images/{stem}/{img_filename}",
            text_path=f"extracted_text/{stem}/{txt_filename}",
            char_count=len(page_text),
        )
        records.append(record)

    doc.close()
    return records

def extract_all() -> list[PageRecord]:
    """Extract every PDF listed in PDF_CORPUS.

    PRINTS a per-PDF summary and a grand total.
    """

    all_records: list[PageRecord] = []
    start = time.time()

    for pdf_filename, fiscal_year in PDF_CORPUS.items():
        print(f"Extracting {pdf_filename} ({fiscal_year})...")
        t0 = time.time()
        records = extract_pdf(pdf_filename, fiscal_year)
        elapsed = time.time() - t0

        empty_pages = sum(1 for r in records if r.char_count == 0)
        print(
            f" -> {len(records)} pages,"
            f"{empty_pages} empty-text pages, "
            f"{elapsed:.1f}s"
        )
        all_records.extend(records)

    total_elapsed = time.time() - start
    print(
        f"\nDone. {len(all_records)} total pages "
        f"across {len(PDF_CORPUS)} PDFs "
        f"in {total_elapsed:.1f}s."
    )

    pages_data = [r.model_dump() for r in all_records]
    PAGES_JSON.write_text(json.dumps(pages_data,indent=2),encoding="utf-8")
    print(f"Saved {len(all_records)} page records to {PAGES_JSON}")
    return all_records

if __name__ == "__main__":
    extract_all()