import fitz
from pathlib import Path

def render_pdf_to_images(pdf_path, out_dir="pages",dpi=200):
    Path(out_dir).mkdir(exist_ok=True)
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        img_path = f"{out_dir}/page_{i:03d}.png"
        pix.save(img_path)
        pages.append({"page":i,"path":img_path})
    doc.close()

    print(f"Rendered {len(pages)} pages to '{out_dir}/'")
    return pages

pages = render_pdf_to_images("Performance_Bond_Sample.pdf")