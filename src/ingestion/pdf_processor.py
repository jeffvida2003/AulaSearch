"""
Módulo de processamento de PDFs usando PyMuPDF
"""
import logging
from pathlib import Path
from typing import List, Dict, Any

import fitz  # PyMuPDF

from src.config import get_settings

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Processador de arquivos PDF para extração de texto"""
    
    def __init__(self):
        """Inicializa o processador de PDFs"""
        self.settings = get_settings()
    
    def extract_text_from_pdf(self, pdf_path: Path | str) -> List[Dict[str, Any]]:
        """
        Extrai texto de um PDF preservando informação de páginas
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Lista de dicionários com informação por página:
            [
                {
                    "page_number": 1,
                    "text": "Conteúdo da página 1...",
                    "char_count": 1234
                },
                ...
            ]
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")
        
        logger.info(f"Extraindo texto do PDF: {pdf_path.name}")
        
        pages_data: List[Dict[str, Any]] = []
        
        # Abre o PDF
        doc = fitz.open(pdf_path)
        
        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extrai o texto da página
                text = page.get_text()
                
                # Remove espaços em branco excessivos
                text = self._clean_text(text)
                
                page_data = {
                    "page_number": page_num + 1,  # Páginas começam em 1
                    "text": text,
                    "char_count": len(text)
                }
                
                pages_data.append(page_data)
                
                logger.debug(
                    f"Página {page_num + 1}/{len(doc)}: {len(text)} caracteres"
                )
        
        finally:
            doc.close()
        
        total_chars = sum(p["char_count"] for p in pages_data)
        logger.info(
            f"Extração concluída: {len(pages_data)} páginas, "
            f"{total_chars} caracteres totais"
        )
        
        return pages_data
    
    def extract_full_text(self, pdf_path: Path | str) -> str:
        """
        Extrai todo o texto do PDF como uma única string
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Texto completo do PDF
        """
        pages_data = self.extract_text_from_pdf(pdf_path)
        
        # Junta todas as páginas com separador
        full_text = "\n\n".join([
            f"=== Página {page['page_number']} ===\n{page['text']}"
            for page in pages_data
        ])
        
        return full_text
    
    def get_pdf_metadata(self, pdf_path: Path | str) -> Dict[str, Any]:
        """
        Extrai metadados do PDF
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Dicionário com metadados (título, autor, etc.)
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")
        
        doc = fitz.open(pdf_path)
        
        try:
            metadata = {
                "filename": pdf_path.name,
                "page_count": len(doc),
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "creator": doc.metadata.get("creator", ""),
                "producer": doc.metadata.get("producer", ""),
                "creation_date": doc.metadata.get("creationDate", ""),
                "modification_date": doc.metadata.get("modDate", ""),
            }
        finally:
            doc.close()
        
        return metadata
    
    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Limpa o texto extraído removendo espaços excessivos
        
        Args:
            text: Texto bruto
            
        Returns:
            Texto limpo
        """
        # Remove múltiplas quebras de linha
        text = "\n".join(line.strip() for line in text.split("\n"))
        
        # Remove linhas vazias duplicadas
        lines = []
        prev_empty = False
        for line in text.split("\n"):
            is_empty = not line.strip()
            if not (is_empty and prev_empty):
                lines.append(line)
            prev_empty = is_empty
        
        return "\n".join(lines)
    
    def process_pdf(self, pdf_path: Path | str) -> Dict[str, Any]:
        """
        Processa um PDF completo: extrai texto e metadados
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Dicionário com texto por página e metadados:
            {
                "metadata": {...},
                "pages": [{page_number, text, char_count}, ...],
                "full_text": "texto completo"
            }
        """
        pdf_path = Path(pdf_path)
        
        logger.info(f"Processando PDF: {pdf_path.name}")
        
        # Extrai metadados
        metadata = self.get_pdf_metadata(pdf_path)
        
        # Extrai texto por página
        pages = self.extract_text_from_pdf(pdf_path)
        
        # Gera texto completo
        full_text = "\n\n".join([page["text"] for page in pages])
        
        result = {
            "metadata": metadata,
            "pages": pages,
            "full_text": full_text,
        }
        
        logger.info(f"PDF processado: {metadata['page_count']} páginas")
        
        return result
