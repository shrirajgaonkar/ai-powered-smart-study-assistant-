from app.rag.chunking import RecursiveSplitter, process_document

def test_recursive_splitter():
    text = "Header 1\n\nBody paragraph 1.\nBody paragraph 2."
    splitter = RecursiveSplitter(chunk_size=15, overlap=0)
    chunks = splitter.split_text(text)
    assert len(chunks) > 1

def test_process_document():
    doc_id = "test-doc-123"
    text = "A simple document. With two sentences."
    metadata = {"title": "Test"}
    
    chunks = process_document(doc_id, text, metadata)
    assert len(chunks) > 0
    assert chunks[0]["chunk_id"] is not None
    assert chunks[0]["metadata"]["doc_id"] == doc_id
