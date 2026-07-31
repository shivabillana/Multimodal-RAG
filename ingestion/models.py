from pydantic import BaseModel, Field

class PageRecord(BaseModel):
    """One extracted page from a PDF.
    Produced by the extract stage, consumed by the chunk stage.
    """

    source_doc: str = Field(...,description="Original PDF filename, e.g. 'nvidia_fy24'")
    fiscal_year: str = Field(...,description="Fiscal yeat label, e.g. 'FY2024")

    page_number: int = Field(...,ge=1,description="1-indexed page number")

    text: str = Field(...,description="Extracted text (may be empty for image-only pages)")

    image_path: str = Field(...,description="Absolute path to rendered PNG")

    text_path: str = Field(...,description="Absolute path to the saved text file")

    char_count: int = Field(...,ge=0, description="len(text), cached for convenience")

class Chunk(BaseModel):
    """One chunk of text ready for embedding.

    Produced by the chunk stage, consumed by the embed stage.
    Every field here will also become metadata on the Qdrant point,
    so it can be filtered/displayed at retrieval time.
    """

    chunk_id: str = Field(..., description="Deterministic ID, e.g. 'nvidia_fy24_p042_c03'")
    source_doc: str = Field(..., description="Original PDF filename")
    fiscal_year: str = Field(..., description="Fiscal year label, e.g. 'FY2024'")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    chunk_index_on_page: int = Field(..., ge=0, description="0-indexed order within the page")
    text: str = Field(..., min_length=1, description="Chunk text (non-empty)")
    char_count: int = Field(..., ge=1, description="len(text)")