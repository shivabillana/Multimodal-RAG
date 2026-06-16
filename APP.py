import warnings
warnings.filterwarnings("ignore", message="'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated")

import gradio as gr
import RAG_CORE as rag



def ui_ingest(file_path, company, year, progress=gr.Progress()):
    if not file_path:
        return "Please upload a PDF first."
    if not company or not company.strip():
        return "Please enter a company name."

    # bridge Gradio's progress object to rag_core's generic callback
    n = rag.ingest_file(
        file_path, company, year,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    return f"Indexed {n} pages of {company.strip()} ({int(year)})."


def ui_answer(question, company):
    if not question or not question.strip():
        return "Type a question first.", ""
    if not company:
        return "Pick a company first.", ""

    ans, hits = rag.answer(question, company)
    src = "\n".join(
        f"{h.payload.get('company','?')} {h.payload.get('year','?')} — "
        f"page {h.payload.get('page','?')}  ({h.payload.get('path','')})"
        for h in hits
    )
    return ans, src


with gr.Blocks(title="Annual Report RAG") as app:
    gr.Markdown("# Annual Report Q&A\nUpload company 10-Ks, then ask questions grounded in them.")

    with gr.Tab("Upload a document"):
        pdf  = gr.File(label="PDF (10-K / annual report)", file_types=[".pdf"], type="filepath")
        comp = gr.Textbox(label="Company", placeholder="e.g. NVIDIA")
        yr   = gr.Number(label="Year", value=2024, precision=0)
        ing_btn = gr.Button("Ingest document", variant="primary")
        ing_out = gr.Textbox(label="Status", interactive=False)
        ing_btn.click(ui_ingest, [pdf, comp, yr], ing_out)

    with gr.Tab("Ask a question"):
        with gr.Row():
            q_comp  = gr.Dropdown(label="Company", choices=rag.list_companies(),
                                  allow_custom_value=True, scale=2)
            refresh = gr.Button("Refresh", scale=0)
        q = gr.Textbox(label="Question", placeholder="What was total revenue?", lines=2)
        ask_btn = gr.Button("Ask", variant="primary")
        ans_out = gr.Textbox(label="Answer", interactive=False, lines=10)
        src_out = gr.Textbox(label="Sources", interactive=False, lines=3)

        ask_btn.click(ui_answer, [q, q_comp], [ans_out, src_out])
        refresh.click(lambda: gr.update(choices=rag.list_companies()), None, q_comp)


if __name__ == "__main__":
    app.launch()