"""
Módulo de chunking semântico de texto
"""
from dataclasses import dataclass
from typing import List

from src.config import get_settings


@dataclass
class DocumentChunk:
    """Representa um chunk de documento com metadados"""
    text: str
    chunk_index: int
    source_file: str
    source_type: str  # "video" ou "pdf"
    # Metadados específicos por tipo
    timestamp_start: str | None = None  # Para vídeos: "00:12:34.56"
    timestamp_end: str | None = None    # Para vídeos: "00:12:48.90"
    page_number: int | None = None       # Para PDFs: número da página


class TextChunker:
    """Chunker de texto com overlap para preservar contexto"""
    
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        """
        Inicializa o chunker
        
        Args:
            chunk_size: Tamanho máximo do chunk em tokens (None = usar config)
            chunk_overlap: Overlap entre chunks em tokens (None = usar config)
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
    
    def chunk_text(
        self,
        text: str,
        source_file: str,
        source_type: str,
        **metadata
    ) -> List[DocumentChunk]:
        """
        Divide o texto em chunks com overlap
        
        Args:
            text: Texto a ser dividido
            source_file: Nome do arquivo de origem
            source_type: Tipo da fonte ("video" ou "pdf")
            **metadata: Metadados adicionais (timestamp_start, timestamp_end, page_number, etc.)
            
        Returns:
            Lista de DocumentChunk
        """
        if not text.strip():
            return []
        
        # Aproximação simples: ~4 caracteres por token (média para português)
        chars_per_token = 4
        chunk_size_chars = self.chunk_size * chars_per_token
        overlap_chars = self.chunk_overlap * chars_per_token
        
        chunks: List[DocumentChunk] = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Define o fim do chunk
            end = start + chunk_size_chars
            
            # Se não é o último chunk, tenta quebrar em uma frase completa
            if end < len(text):
                # Procura por pontuação para quebra natural
                search_end = min(end + 100, len(text))  # Busca até 100 chars à frente
                last_period = text.rfind(".", start, search_end)
                last_newline = text.rfind("\n", start, search_end)
                last_break = max(last_period, last_newline)
                
                if last_break > start:
                    end = last_break + 1
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = DocumentChunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    source_file=source_file,
                    source_type=source_type,
                    timestamp_start=metadata.get("timestamp_start"),
                    timestamp_end=metadata.get("timestamp_end"),
                    page_number=metadata.get("page_number"),
                )
                chunks.append(chunk)
                chunk_index += 1
            
            # Avança com overlap
            start = end - overlap_chars if end < len(text) else end
            
            # Evita loop infinito
            if start <= 0 and chunk_index > 0:
                break
        
        return chunks
    
    def chunk_transcript_segments(
        self,
        segments: List[dict],
        source_file: str
    ) -> List[DocumentChunk]:
        """
        Cria chunks a partir de segmentos de transcrição com timestamps
        
        Args:
            segments: Lista de segmentos do WhisperX com formato:
                [{"start": 12.5, "end": 18.3, "text": "...", "words": [...]}, ...]
            source_file: Nome do arquivo de vídeo
            
        Returns:
            Lista de DocumentChunk com timestamps precisos
        """
        chunks: List[DocumentChunk] = []
        
        # Agrupa segmentos até atingir o tamanho do chunk
        current_text = []
        current_start = None
        current_end = None
        chunk_index = 0
        chars_per_token = 4
        max_chars = self.chunk_size * chars_per_token
        
        for segment in segments:
            segment_text = segment.get("text", "").strip()
            if not segment_text:
                continue
            
            # Se é o primeiro segmento do chunk
            if current_start is None:
                current_start = segment.get("start", 0.0)
            
            current_text.append(segment_text)
            current_end = segment.get("end", 0.0)
            
            # Se o chunk já está grande o suficiente
            combined_text = " ".join(current_text)
            if len(combined_text) >= max_chars:
                chunk = DocumentChunk(
                    text=combined_text,
                    chunk_index=chunk_index,
                    source_file=source_file,
                    source_type="video",
                    timestamp_start=self._format_timestamp(current_start),
                    timestamp_end=self._format_timestamp(current_end),
                )
                chunks.append(chunk)
                
                # Reset para próximo chunk com overlap
                if self.chunk_overlap > 0:
                    # Mantém última frase para overlap
                    overlap_text = current_text[-1] if current_text else ""
                    current_text = [overlap_text] if overlap_text else []
                else:
                    current_text = []
                
                current_start = None
                chunk_index += 1
        
        # Adiciona o último chunk se houver texto restante
        if current_text:
            chunk = DocumentChunk(
                text=" ".join(current_text),
                chunk_index=chunk_index,
                source_file=source_file,
                source_type="video",
                timestamp_start=self._format_timestamp(current_start or 0.0),
                timestamp_end=self._format_timestamp(current_end or 0.0),
            )
            chunks.append(chunk)
        
        return chunks
    
    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """
        Formata timestamp de segundos para HH:MM:SS.ss
        
        Args:
            seconds: Tempo em segundos
            
        Returns:
            String formatada (ex: "00:12:34.56")
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
