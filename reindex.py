#!/usr/bin/env python3
"""
Reindexação da base usando o novo modelo nomic-embed-text via LM Studio.
Lê transcrições JSON já existentes + PDFs e grava na nova collection.

Uso:
    python reindex.py            # reindexar tudo
    python reindex.py --reset    # apaga a collection antes de indexar
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

from tqdm import tqdm

from src.config import get_settings
from src.ingestion.chunker import TextChunker, DocumentChunk
from src.ingestion.pdf_processor import PDFProcessor
from src.vectorstore.chromadb_manager import ChromaDBManager

logging.basicConfig(
    level=logging.WARNING,   # silencia logs verbosos de libs
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logging.getLogger("src").setLevel(logging.INFO)
logger = logging.getLogger(__name__)


def load_transcript_chunks(json_path: Path, chunker: TextChunker) -> List[DocumentChunk]:
    """Carrega transcrição JSON e gera chunks por segmentos."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    source_file = json_path.stem + ".mp4"  # nome do vídeo original

    return chunker.chunk_transcript_segments(
        segments=segments,
        source_file=source_file
    )


def load_pdf_chunks(pdf_path: Path, chunker: TextChunker, pdf_processor: PDFProcessor) -> List[DocumentChunk]:
    """Extrai texto do PDF e gera chunks por página."""
    pages = pdf_processor.extract_text_from_pdf(pdf_path)
    chunks: List[DocumentChunk] = []
    global_idx = 0

    for page in pages:
        page_chunks = chunker.chunk_text(
            text=page["text"],
            source_file=pdf_path.name,
            source_type="pdf",
            page_number=page["page_number"]
        )
        for c in page_chunks:
            c.chunk_index = global_idx
            global_idx += 1
        chunks.extend(page_chunks)

    return chunks


def main():
    parser = argparse.ArgumentParser(description="Reindexação com nomic-embed-text via LM Studio")
    parser.add_argument("--reset", action="store_true", help="Apaga a collection antes de indexar")
    args = parser.parse_args()

    settings = get_settings()

    print("\n" + "=" * 65)
    print("Reindexação — nomic-embed-text via LM Studio")
    print("=" * 65)
    print(f"  Collection : {settings.chromadb_collection_name}")
    print(f"  Embed model: {settings.embedding_model}")
    print(f"  LM Studio  : {settings.lm_studio_url}")
    print("=" * 65 + "\n")

    chunker       = TextChunker()
    pdf_processor = PDFProcessor()
    db_manager    = ChromaDBManager()

    if args.reset:
        db_manager.client.delete_collection(settings.chromadb_collection_name)
        db_manager.collection = db_manager.client.get_or_create_collection(
            name=settings.chromadb_collection_name,
            metadata={
                "description": "AulaSearch — nomic-embed-text",
                "hnsw:space": "cosine"
            }
        )
        print("Collection resetada.\n")

    # ── Transcrições ──────────────────────────────────────────────
    transcripts_dir = settings.transcripts_dir
    json_files = sorted(transcripts_dir.glob("*.json"))
    print(f"Transcrições encontradas: {len(json_files)}")

    already_indexed, _ = db_manager.list_sources()

    total_video_chunks = 0
    for json_path in tqdm(json_files, desc="Vídeos"):
        source_file = json_path.stem + ".mp4"
        if source_file in already_indexed:
            continue
        try:
            chunks = load_transcript_chunks(json_path, chunker)
            if chunks:
                db_manager.add_documents(chunks)
                total_video_chunks += len(chunks)
        except Exception as e:
            tqdm.write(f"  ⚠ Erro em {json_path.name}: {e}")

    print(f"✓ {total_video_chunks} chunks de vídeo indexados\n")

    # ── PDFs ──────────────────────────────────────────────────────
    pdfs_dir = settings.pdfs_dir
    pdf_files = sorted(pdfs_dir.glob("*.pdf")) + sorted(pdfs_dir.glob("*.PDF"))
    print(f"PDFs encontrados: {len(pdf_files)}")

    _, pdfs_indexed = db_manager.list_sources()

    total_pdf_chunks = 0
    for pdf_path in tqdm(pdf_files, desc="PDFs"):
        if pdf_path.name in pdfs_indexed:
            continue
        try:
            chunks = load_pdf_chunks(pdf_path, chunker, pdf_processor)
            if chunks:
                db_manager.add_documents(chunks)
                total_pdf_chunks += len(chunks)
        except Exception as e:
            tqdm.write(f"  ⚠ Erro em {pdf_path.name}: {e}")

    print(f"✓ {total_pdf_chunks} chunks de PDF indexados\n")

    # ── Resumo ────────────────────────────────────────────────────
    stats = db_manager.get_collection_stats()
    print("=" * 65)
    print(f"Reindexação concluída!")
    print(f"  Total na collection: {stats['total_documents']} documentos")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
