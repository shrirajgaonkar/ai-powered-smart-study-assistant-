def evaluate_faithfulness(answer_text: str, returned_chunk_ids: list[str]) -> bool:
    found_citation = any(cid in answer_text for cid in returned_chunk_ids)
    
    if "Not found in your notes." in answer_text:
        return True
        
    return found_citation
