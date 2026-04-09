#!/usr/bin/env python3
"""
Script CLI para ingestão de vídeos e PDFs no AulaSearch

Uso:
    python ingest.py --videos-dir data/videos --pdfs-dir data/pdfs
    python ingest.py --videos-dir data/videos --force-reindex
    python ingest.py --pdfs-dir data/pdfs
    python ingest.py --reset  # Limpa toda a collection
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import List

from tqdm import tqdm

from src.config import get_settings
from src.ingestion.video_processor import VideoProcessor
from src.ingestion.pdf_processor import PDFProcessor
from src.ingestion.chunker import TextChunker, DocumentChunk
from src.vectorstore.chromadb_manager import ChromaDBManager

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("aulasearch_ingest.log")
    ]
)
logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Pipeline de ingestão de vídeos e PDFs"""
    
    def __init__(self, force_reindex: bool = False):
        """
        Inicializa o pipeline
        
        Args:
            force_reindex: Se True, reprocessa arquivos mesmo que já estejam indexados
        """
        self.settings = get_settings()
        self.force_reindex = force_reindex
        
        # Inicializa os processadores básicos
        logger.info("Inicializando processadores...")
        self._video_processor = None  # Lazy loading para evitar erro se só processar PDFs
        self.pdf_processor = PDFProcessor()
        self.chunker = TextChunker()
        self.db_manager = ChromaDBManager()
        
        logger.info("Pipeline inicializado com sucesso")
    
    @property
    def video_processor(self):
        """Lazy loading do VideoProcessor (só carrega quando necessário)"""
        if self._video_processor is None:
            logger.info("Carregando VideoProcessor...")
            self._video_processor = VideoProcessor()
        return self._video_processor
    
    def process_videos(self, videos_dir: Path) -> int:
        """
        Processa todos os vídeos de um diretório
        
        Args:
            videos_dir: Diretório contendo vídeos MP4
            
        Returns:
            Número total de chunks adicionados
        """
        if not videos_dir.exists():
            logger.warning(f"Diretório de vídeos não encontrado: {videos_dir}")
            return 0
        
        # Lista vídeos MP4
        video_files = list(videos_dir.glob("*.mp4")) + list(videos_dir.glob("*.MP4"))
        
        if not video_files:
            logger.warning(f"Nenhum vídeo MP4 encontrado em: {videos_dir}")
            return 0
        
        logger.info(f"Encontrados {len(video_files)} vídeos para processar")
        
        total_chunks = 0
        
        for video_path in tqdm(video_files, desc="Processando vídeos"):
            try:
                # Verifica se já foi indexado
                if not self.force_reindex:
                    videos_indexed, _ = self.db_manager.list_sources()
                    if video_path.name in videos_indexed:
                        logger.info(f"Vídeo já indexado (pulando): {video_path.name}")
                        continue
                
                logger.info(f"Processando vídeo: {video_path.name}")
                
                # Transcreve o vídeo (ou carrega transcrição existente)
                transcription = self.video_processor.process_video(
                    video_path,
                    force_retranscribe=self.force_reindex
                )
                
                # Cria chunks a partir dos segmentos
                chunks = self.chunker.chunk_transcript_segments(
                    segments=transcription["segments"],
                    source_file=video_path.name
                )
                
                logger.info(f"Gerados {len(chunks)} chunks do vídeo {video_path.name}")
                
                # Adiciona ao ChromaDB
                if chunks:
                    added = self.db_manager.add_documents(chunks)
                    total_chunks += added
                    logger.info(f"✓ {video_path.name}: {added} chunks indexados")
                
            except Exception as e:
                logger.error(f"Erro ao processar {video_path.name}: {e}", exc_info=True)
                continue
        
        return total_chunks
    
    def process_pdfs(self, pdfs_dir: Path) -> int:
        """
        Processa todos os PDFs de um diretório
        
        Args:
            pdfs_dir: Diretório contendo PDFs
            
        Returns:
            Número total de chunks adicionados
        """
        if not pdfs_dir.exists():
            logger.warning(f"Diretório de PDFs não encontrado: {pdfs_dir}")
            return 0
        
        # Lista PDFs
        pdf_files = list(pdfs_dir.glob("*.pdf")) + list(pdfs_dir.glob("*.PDF"))
        
        if not pdf_files:
            logger.warning(f"Nenhum PDF encontrado em: {pdfs_dir}")
            return 0
        
        logger.info(f"Encontrados {len(pdf_files)} PDFs para processar")
        
        total_chunks = 0
        
        for pdf_path in tqdm(pdf_files, desc="Processando PDFs"):
            try:
                # Verifica se já foi indexado
                if not self.force_reindex:
                    _, pdfs_indexed = self.db_manager.list_sources()
                    if pdf_path.name in pdfs_indexed:
                        logger.info(f"PDF já indexado (pulando): {pdf_path.name}")
                        continue
                
                logger.info(f"Processando PDF: {pdf_path.name}")
                
                # Processa o PDF
                pdf_data = self.pdf_processor.process_pdf(pdf_path)
                
                # Cria chunks por página com índice global
                all_chunks: List[DocumentChunk] = []
                global_chunk_index = 0
                
                for page in pdf_data["pages"]:
                    page_chunks = self.chunker.chunk_text(
                        text=page["text"],
                        source_file=pdf_path.name,
                        source_type="pdf",
                        page_number=page["page_number"]
                    )
                    # Atualiza o chunk_index para ser global ao PDF
                    for chunk in page_chunks:
                        chunk.chunk_index = global_chunk_index
                        global_chunk_index += 1
                    
                    all_chunks.extend(page_chunks)
                
                logger.info(f"Gerados {len(all_chunks)} chunks do PDF {pdf_path.name}")
                
                # Adiciona ao ChromaDB
                if all_chunks:
                    added = self.db_manager.add_documents(all_chunks)
                    total_chunks += added
                    logger.info(f"✓ {pdf_path.name}: {added} chunks indexados")
                
            except Exception as e:
                logger.error(f"Erro ao processar {pdf_path.name}: {e}", exc_info=True)
                continue
        
        return total_chunks
    
    def run(self, videos_dir: Path | None = None, pdfs_dir: Path | None = None):
        """
        Executa o pipeline completo
        
        Args:
            videos_dir: Diretório de vídeos (None = usar config)
            pdfs_dir: Diretório de PDFs (None = usar config)
        """
        videos_dir = videos_dir or self.settings.videos_dir
        pdfs_dir = pdfs_dir or self.settings.pdfs_dir
        
        logger.info("=" * 70)
        logger.info("INICIANDO PIPELINE DE INGESTÃO DO VIDLENS")
        logger.info("=" * 70)
        
        # Estatísticas iniciais
        initial_stats = self.db_manager.get_collection_stats()
        logger.info(f"Documentos iniciais na collection: {initial_stats['total_documents']}")
        
        total_chunks = 0
        
        # Processa vídeos
        if videos_dir:
            logger.info(f"\n{'=' * 70}")
            logger.info(f"PROCESSANDO VÍDEOS: {videos_dir}")
            logger.info(f"{'=' * 70}")
            video_chunks = self.process_videos(videos_dir)
            total_chunks += video_chunks
            logger.info(f"Total de chunks de vídeos adicionados: {video_chunks}")
        
        # Processa PDFs
        if pdfs_dir:
            logger.info(f"\n{'=' * 70}")
            logger.info(f"PROCESSANDO PDFs: {pdfs_dir}")
            logger.info(f"{'=' * 70}")
            pdf_chunks = self.process_pdfs(pdfs_dir)
            total_chunks += pdf_chunks
            logger.info(f"Total de chunks de PDFs adicionados: {pdf_chunks}")
        
        # Estatísticas finais
        final_stats = self.db_manager.get_collection_stats()
        
        logger.info(f"\n{'=' * 70}")
        logger.info("INGESTÃO CONCLUÍDA")
        logger.info(f"{'=' * 70}")
        logger.info(f"Total de chunks adicionados: {total_chunks}")
        logger.info(f"Total de documentos na collection: {final_stats['total_documents']}")
        
        # Lista fontes indexadas
        videos_indexed, pdfs_indexed = self.db_manager.list_sources()
        logger.info(f"Vídeos indexados: {len(videos_indexed)}")
        logger.info(f"PDFs indexados: {len(pdfs_indexed)}")


def main():
    """Função principal do CLI"""
    parser = argparse.ArgumentParser(
        description="AulaSearch - Ingestão de vídeos e PDFs para busca semântica",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  # Processar vídeos e PDFs dos diretórios padrão
  python ingest.py
  
  # Processar apenas vídeos de um diretório específico
  python ingest.py --videos-dir /caminho/para/videos
  
  # Processar apenas PDFs
  python ingest.py --pdfs-dir /caminho/para/pdfs
  
  # Forçar reindexação de tudo
  python ingest.py --force-reindex
  
  # Resetar a collection (limpar tudo)
  python ingest.py --reset
  
  # Listar arquivos já indexados
  python ingest.py --list
        """
    )
    
    parser.add_argument(
        "--videos-dir",
        type=Path,
        help="Diretório contendo vídeos MP4 (padrão: data/videos)"
    )
    
    parser.add_argument(
        "--pdfs-dir",
        type=Path,
        help="Diretório contendo arquivos PDF (padrão: data/pdfs)"
    )
    
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Força reindexação mesmo de arquivos já processados"
    )
    
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Remove todos os documentos da collection antes de processar"
    )
    
    parser.add_argument(
        "--list",
        action="store_true",
        help="Lista arquivos já indexados e sai"
    )
    
    args = parser.parse_args()
    
    try:
        # Inicializa DB manager para operações especiais
        db_manager = ChromaDBManager()
        
        # Lista arquivos indexados
        if args.list:
            videos, pdfs = db_manager.list_sources()
            stats = db_manager.get_collection_stats()
            
            print(f"\n{'=' * 70}")
            print(f"ARQUIVOS INDEXADOS - Collection: {stats['collection_name']}")
            print(f"{'=' * 70}")
            print(f"Total de documentos: {stats['total_documents']}\n")
            
            print(f"Vídeos ({len(videos)}):")
            for v in videos:
                print(f"  - {v}")
            
            print(f"\nPDFs ({len(pdfs)}):")
            for p in pdfs:
                print(f"  - {p}")
            
            return
        
        # Reset da collection
        if args.reset:
            confirm = input("⚠️  ATENÇÃO: Isso vai remover TODOS os documentos. Confirma? (digite 'sim'): ")
            if confirm.lower() == "sim":
                db_manager.reset_collection()
                logger.info("Collection resetada com sucesso")
            else:
                logger.info("Reset cancelado")
                return
        
        # Executa o pipeline
        pipeline = IngestionPipeline(force_reindex=args.force_reindex)
        
        # Se nenhum diretório foi especificado, usa os padrões
        if not args.videos_dir and not args.pdfs_dir:
            pipeline.run()
        else:
            pipeline.run(videos_dir=args.videos_dir, pdfs_dir=args.pdfs_dir)
        
    except KeyboardInterrupt:
        logger.info("\n\nIngestão interrompida pelo usuário")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Erro fatal durante a ingestão: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
