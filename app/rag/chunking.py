import re
import uuid
from typing import List, Dict, Any

class RecursiveSplitter:
    def __init__(self, chunk_size: int = 3200, overlap: int = 400):
        self.chunk_size = chunk_size
        self.overlap = overlap
        # Split on headers, double newlines, single newlines, sentences, then words
        self.separators = [
            r"\n##?#? ",
            r"\n\n",
            r"\n",
            r"(?<=[.?!])\s+",
            r"\s+"
        ]

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]
            
        if not separators:
            # Fallback to hard character split if no separators left
            chunks = []
            for i in range(0, len(text), self.chunk_size - self.overlap):
                chunks.append(text[i:i + self.chunk_size])
            return chunks

        sep = separators[0]
        # Check if separator exists in text
        if not re.search(sep, text):
            return self._split(text, separators[1:])

        splits = re.split(sep, text)
        chunks = []
        current_chunk = ""

        for part in splits:
            if not part.strip():
                continue
                
            # If a single part is larger than chunk size, recurse on it
            if len(part) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                sub_chunks = self._split(part, separators[1:])
                chunks.extend(sub_chunks)
                continue

            if len(current_chunk) + len(part) < self.chunk_size:
                current_chunk += (" " if sep == r"\s+" else "\n") + part if current_chunk else part
            else:
                chunks.append(current_chunk.strip())
                # Handle overlap
                overlap_text = current_chunk[-self.overlap:] if len(current_chunk) > self.overlap else current_chunk
                current_chunk = overlap_text + (" " if sep == r"\s+" else "\n") + part

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

def process_document(doc_id: str, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    splitter = RecursiveSplitter()
    raw_chunks = splitter.split_text(text)
    
    processed_chunks = []
    for i, content in enumerate(raw_chunks):
        chunk_id = str(uuid.uuid4())
        chunk_meta = metadata.copy()
        chunk_meta.update({
            "doc_id": doc_id,
            "chunk_index": i
        })
        processed_chunks.append({
            "chunk_id": chunk_id,
            "text": content,
            "metadata": chunk_meta
        })
    return processed_chunks
