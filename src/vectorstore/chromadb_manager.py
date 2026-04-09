"""
Módulo de gerenciamento do ChromaDB para armazenamento vetorial
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import get_settings
from src.ingestion.chunker import DocumentChunk
from src.vectorstore.embeddings import EmbeddingsGenerator

logger = logging.getLogger(__name__)


class ChromaDBManager:
    """Gerenciador do ChromaDB para indexação e busca semântica"""
    
    def __init__(self, collection_name: str | None = None, persist_directory: Path | str | None = None):
        """
        Inicializa o gerenciador do ChromaDB
        
        Args:
            collection_name: Nome da collection (None = usar config)
            persist_directory: Diretório de persistência (None = usar config)
        """
        settings = get_settings()
        self.collection_name = collection_name or settings.chromadb_collection_name
        self.persist_directory = Path(persist_directory or settings.chromadb_dir)
        
        logger.info(f"Inicializando ChromaDB: collection={self.collection_name}, dir={self.persist_directory}")
        
        # Cria o diretório se não existir
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Inicializa o cliente ChromaDB com persistência
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Obtém ou cria a collection (cosine similarity para embeddings de texto)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "Base de conhecimento do curso Mastering IA - Alura",
                "hnsw:space": "cosine"
            }
        )
        
        # Inicializa o gerador de embeddings
        self.embeddings_generator = EmbeddingsGenerator()
        
        logger.info(f"ChromaDB inicializado. Collection: {self.collection.count()} documentos")
    
    def add_documents(self, chunks: List[DocumentChunk]) -> int:
        """
        Adiciona documentos (chunks) à collection
        
        Args:
            chunks: Lista de DocumentChunk para adicionar
            
        Returns:
            Número de documentos adicionados
        """
        if not chunks:
            logger.warning("Nenhum chunk para adicionar")
            return 0
        
        logger.info(f"Adicionando {len(chunks)} chunks ao ChromaDB")
        
        # Prepara os dados para inserção
        texts = [chunk.text for chunk in chunks]
        ids = [
            f"{chunk.source_file}_{chunk.source_type}_{chunk.chunk_index}"
            for chunk in chunks
        ]
        
        # Gera embeddings
        embeddings = self.embeddings_generator.generate_embeddings(texts)
        
        # Prepara metadados
        metadatas = []
        for chunk in chunks:
            metadata = {
                "source_type": chunk.source_type,
                "source_file": chunk.source_file,
                "chunk_index": chunk.chunk_index,
            }
            
            # Adiciona metadados específicos do tipo
            if chunk.source_type == "video":
                if chunk.timestamp_start:
                    metadata["timestamp_start"] = chunk.timestamp_start
                if chunk.timestamp_end:
                    metadata["timestamp_end"] = chunk.timestamp_end
            elif chunk.source_type == "pdf":
                if chunk.page_number is not None:
                    metadata["page_number"] = chunk.page_number
            
            metadatas.append(metadata)
        
        # Adiciona à collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
        
        logger.info(f"{len(chunks)} chunks adicionados com sucesso")
        return len(chunks)
    
    def search(
        self,
        query: str,
        top_k: int | None = None,
        filter_source_type: str | None = None,
        exclude_sources: List[str] | None = None
    ) -> List[Dict[str, Any]]:
        """
        Realiza busca semântica na collection
        
        Args:
            query: Texto da consulta
            top_k: Número de resultados a retornar (None = usar config)
            filter_source_type: Filtrar por tipo de fonte ("video" ou "pdf")
            
        Returns:
            Lista de resultados ordenados por relevância:
            [
                {
                    "text": "conteúdo do chunk",
                    "score": 0.95,
                    "metadata": {
                        "source_type": "video",
                        "source_file": "aula_05.mp4",
                        "timestamp_start": "00:12:34.56",
                        ...
                    }
                },
                ...
            ]
        """
        settings = get_settings()
        top_k = top_k or settings.search_top_k
        
        logger.info(f"Buscando: '{query}' (top_k={top_k}, filter={filter_source_type})")
        
        # Gera embedding da query
        query_embedding = self.embeddings_generator.generate_single_embedding(query)
        
        def _query_type(source_type: str | None, n: int) -> List[Dict[str, Any]]:
            """Executa uma query e retorna resultados formatados."""
            where_filter = {"source_type": source_type} if source_type else None
            res = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )
            items = []
            if res["documents"] and res["documents"][0]:
                for i, doc in enumerate(res["documents"][0]):
                    distance = res["distances"][0][i] if res["distances"] else 0.0
                    # Para vetores normalizados (nomic-embed-text), converte L2 → cosseno:
                    # cos_sim = 1 - L2² / 2  (para collection cosine: score = 1 - distance)
                    meta = res["metadatas"][0][i] if res["metadatas"] else {}
                    space = self.collection.metadata.get("hnsw:space", "l2")
                    if space == "cosine":
                        score = 1.0 - distance
                    else:
                        score = max(0.0, 1.0 - (distance ** 2) / 2.0)
                    items.append({
                        "text": doc,
                        "score": score,
                        "metadata": meta
                    })
            return items

        # Por padrão busca apenas vídeos; PDFs somente quando explicitamente filtrado
        effective_type = filter_source_type if filter_source_type else "video"
        formatted_results = _query_type(effective_type, top_k)

        # Aplica exclusão por nome de arquivo
        if exclude_sources:
            terms = [t.lower() for t in exclude_sources]
            formatted_results = [
                r for r in formatted_results
                if not any(term in r["metadata"].get("source_file", "").lower() for term in terms)
            ]
        
        logger.info(f"Busca retornou {len(formatted_results)} resultados")
        return formatted_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Retorna estatísticas da collection
        
        Returns:
            Dicionário com estatísticas:
            {
                "total_documents": 150,
                "videos_count": 100,
                "pdfs_count": 50,
                "collection_name": "alura_mastering_ia"
            }
        """
        total = self.collection.count()
        
        # Conta por tipo de fonte
        videos = self.collection.get(where={"source_type": "video"}, limit=1)
        pdfs = self.collection.get(where={"source_type": "pdf"}, limit=1)
        
        # Conta total de cada tipo (usa count ao invés de get para performance)
        stats = {
            "total_documents": total,
            "collection_name": self.collection_name,
            "persist_directory": str(self.persist_directory),
        }
        
        logger.info(f"Estatísticas: {total} documentos na collection '{self.collection_name}'")
        return stats
    
    def delete_by_source(self, source_file: str) -> int:
        """
        Remove todos os chunks de um arquivo específico
        
        Args:
            source_file: Nome do arquivo fonte
            
        Returns:
            Número de documentos removidos
        """
        logger.info(f"Removendo chunks do arquivo: {source_file}")
        
        # Busca IDs dos documentos do arquivo
        results = self.collection.get(
            where={"source_file": source_file},
            include=[]
        )
        
        ids_to_delete = results["ids"] if results["ids"] else []
        
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
            logger.info(f"{len(ids_to_delete)} chunks removidos")
        else:
            logger.info("Nenhum chunk encontrado para remover")
        
        return len(ids_to_delete)
    
    def reset_collection(self):
        """Remove todos os documentos da collection"""
        logger.warning(f"Resetando collection '{self.collection_name}'")
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Base de conhecimento do curso Mastering IA - Alura"}
        )
        logger.info("Collection resetada")
    
    def list_sources(self) -> Tuple[List[str], List[str]]:
        """
        Lista todos os arquivos fonte indexados
        
        Returns:
            Tupla (videos, pdfs) com listas de nomes de arquivos
        """
        # Busca todos os documentos
        all_docs = self.collection.get(include=["metadatas"])
        
        videos = set()
        pdfs = set()
        
        if all_docs["metadatas"]:
            for metadata in all_docs["metadatas"]:
                source_file = metadata.get("source_file", "")
                source_type = metadata.get("source_type", "")
                
                if source_type == "video":
                    videos.add(source_file)
                elif source_type == "pdf":
                    pdfs.add(source_file)
        
        return sorted(list(videos)), sorted(list(pdfs))
