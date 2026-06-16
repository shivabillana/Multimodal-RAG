from datetime import datetime
from fpdf import FPDF
import RAG_CORE as rag

TESTS = [
    # --- single-year revenue ---
    {"q": "What was NVIDIA's total revenue in fiscal year 2023?",
     "company": "NVIDIA", "expect": ["26,974", "26.97", "27.0 billion"], "mode": "any"},
    {"q": "What was NVIDIA's total revenue in fiscal year 2024?",
     "company": "NVIDIA", "expect": ["60,922", "60.9 billion"], "mode": "any"},
    {"q": "What was NVIDIA's total revenue in fiscal year 2025?",
     "company": "NVIDIA", "expect": ["130,497", "130.5 billion", "130.4 billion"], "mode": "any"},
    {"q": "What was NVIDIA's total revenue in fiscal year 2026?",
     "company": "NVIDIA", "expect": ["215,938", "215.9 billion", "216 billion"], "mode": "any"},

    # --- profitability metrics ---
    {"q": "What was NVIDIA's net income in fiscal year 2024?",
     "company": "NVIDIA", "expect": ["29,760", "29.8 billion", "29.7 billion"], "mode": "any"},
    {"q": "What was NVIDIA's net income in fiscal year 2025?",
     "company": "NVIDIA", "expect": ["72,880", "72.9 billion", "72.8 billion"], "mode": "any"},
    {"q": "What was NVIDIA's net income in fiscal year 2026?",
     "company": "NVIDIA", "expect": ["120,067", "120 billion", "120.1 billion"], "mode": "any"},
    {"q": "What was NVIDIA's gross profit in fiscal year 2025?",
     "company": "NVIDIA", "expect": ["97,858", "97.9 billion"], "mode": "any"},
    {"q": "What was NVIDIA's gross margin in fiscal year 2025?",
     "company": "NVIDIA", "expect": ["75.0", "75%", "74.9"], "mode": "any"},
    {"q": "What was NVIDIA's operating income in fiscal year 2024?",
     "company": "NVIDIA", "expect": ["32,972", "33.0 billion", "32.97"], "mode": "any"},
    {"q": "What was NVIDIA's operating income in fiscal year 2025?",
     "company": "NVIDIA", "expect": ["81,453", "81.5 billion"], "mode": "any"},
    {"q": "What was NVIDIA's cost of revenue in fiscal year 2026?",
     "company": "NVIDIA", "expect": ["62,475", "62.5 billion"], "mode": "any"},

    # --- multi-year / trend ---
    {"q": "Give the total revenue for each of the last three fiscal years.",
     "company": "NVIDIA", "expect": ["60,922", "130,497", "215,938"], "mode": "all"},
    {"q": "How did total revenue change from fiscal 2024 to fiscal 2026?",
     "company": "NVIDIA", "expect": ["60,922", "215,938"], "mode": "all"},
    {"q": "Compare net income in fiscal 2024 versus fiscal 2025.",
     "company": "NVIDIA", "expect": ["29,760", "72,880"], "mode": "all"},

    # --- text-based facts (not on the income-statement table) ---
    {"q": "In fiscal 2026, what percentage of revenue came from the largest direct customer?",
     "company": "NVIDIA", "expect": ["22%", "22 percent"], "mode": "any"},
    {"q": "What are NVIDIA's two reportable segments?",
     "company": "NVIDIA", "expect": ["compute", "graphics"], "mode": "all"},

    # --- trap: no such data exists ---
    {"q": "What was NVIDIA's total revenue in fiscal year 2030?",
     "company": "NVIDIA", "expect": [], "mode": "review"},
]


def norm(s):
    return s.lower().replace(",", "").replace("$", "")


def grade(ans, expect, mode):
    a = norm(ans)
    frags = [norm(e) for e in expect]
    if mode == "review":
        return None
    if mode == "all":
        return all(f in a for f in frags)
    return any(f in a for f in frags)


def clean(s):
    """Make text safe for the PDF's built-in (latin-1) font."""
    repl = {"\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'",
            "\u201c": '"', "\u201d": '"', "\u2022": "*", "\u2026": "..."}
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def write_pdf_report(results, passed, total, model, out_path="eval_report.pdf"):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(0, 10, "RAG Evaluation Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 6, clean(f"Generated: {datetime.now():%Y-%m-%d %H:%M}   |   Model: {model}"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(0, 6, clean(f"Auto-graded score: {passed}/{total}   (+ 1 manual-review trap)"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    for r in results:
        if r["status"] == "PASS":
            pdf.set_text_color(20, 130, 40)
        elif r["status"] == "FAIL":
            pdf.set_text_color(190, 30, 30)
        else:
            pdf.set_text_color(120, 120, 120)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, clean(f"[{r['idx']}] {r['status']}  {r['question']}"),
                       new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)

        pdf.set_font("Helvetica", "", 9)
        if r["expect"]:
            pdf.multi_cell(0, 5, clean(f"Expected: {', '.join(r['expect'])}"),
                           new_x="LMARGIN", new_y="NEXT")
        pdf.multi_cell(0, 5, clean(f"Answer: {r['answer']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.multi_cell(0, 5, clean(f"Sources: {r['sources']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    pdf.output(out_path)


if __name__ == "__main__":
    results = []
    passed = total = 0
    for i, t in enumerate(TESTS, 1):
        ans, hits = rag.answer(t["q"], t["company"])
        ok = grade(ans, t["expect"], t["mode"])
        srcs = ", ".join(f"{h.payload.get('year')}/p{h.payload.get('page')}" for h in hits)
        status = "REVIEW" if ok is None else ("PASS" if ok else "FAIL")
        if ok is not None:
            total += 1
            passed += int(ok)
        results.append({"idx": i, "status": status, "question": t["q"],
                        "expect": t["expect"], "answer": ans.strip(), "sources": srcs})
        print(f"[{i:>2}] {status:6} {t['q']}")
        print(f"      answer:  {ans.strip()[:240]}")
        print(f"      sources: {srcs}\n")

    print(f"Auto-graded score: {passed}/{total}   (+ 1 manual-review trap)")
    write_pdf_report(results, passed, total, rag.VLM)
    print("PDF report saved to eval_report.pdf")
    rag.qc.close()