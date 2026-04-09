"""
Módulo de geração de embeddings — suporta Sentence Transformers ou LM Studio API
"""
import logging
from typing import List

import numpy as np
import requests

from src.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingsGenerator:
    """Gerador de embeddings: usa LM Studio API (se configurado) ou Sentence Transformers"""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self._lm_studio_url = settings.lm_studio_url
        self._use_lm_studio = bool(self._lm_studio_url)

        if self._use_lm_studio:
            logger.info(f"Usando LM Studio para embeddings: {self._lm_studio_url} | modelo: {self.model_name}")
            # detecta dimensão com uma chamada de teste
            sample = self._lm_studio_embed(["test"])
            self.embedding_dim = len(sample[0])
            logger.info(f"Dimensão dos embeddings (LM Studio): {self.embedding_dim}")
        else:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Carregando modelo de embeddings: {self.model_name} no device: {self.device}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Modelo carregado. Dimensão dos embeddings: {self.embedding_dim}")

    def _lm_studio_embed(self, texts: List[str]) -> List[List[float]]:
        """Chama a API de embeddings do LM Studio."""
        resp = requests.post(
            f"{self._lm_studio_url}/embeddings",
            json={"model": self.model_name, "input": texts},
            timeout=120
        )
        resp.raise_for_status()
        return [item["embedding"] for item in resp.json()["data"]]
    
    def generate_embeddings(self, texts: List[str], batch_size: int | None = None) -> np.ndarray:
        """
        Gera embeddings para uma lista de textos
        
        Args:
            texts: Lista de textos para gerar embeddings
            batch_size: Tamanho do batch para processamento (None = usar config)
            
        Returns:
            Array numpy com shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])
        
        settings = get_settings()
        batch_size = batch_size or settings.embedding_batch_size

        logger.info(f"Gerando embeddings para {len(texts)} textos em batches de {batch_size}")

        if self._use_lm_studio:
            all_embs = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                all_embs.extend(self._lm_studio_embed(batch))
                logger.info(f"  {min(i + batch_size, len(texts))}/{len(texts)}")
            embeddings = np.array(all_embs, dtype=np.float32)
        else:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

        logger.info(f"Embeddings gerados: shape {embeddings.shape}")
        return embeddings
    
    def generate_single_embedding(self, text: str) -> np.ndarray:
        """
        Gera embedding para um único texto
        
        Args:
            text: Texto para gerar embedding
            
        Returns:
            Array numpy com shape (embedding_dim,)
        """
        if self._use_lm_studio:
            embedding = np.array(self._lm_studio_embed([text])[0], dtype=np.float32)
        else:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        return embedding
    
    @property
    def dimension(self) -> int:
        """Retorna a dimensão dos embeddings"""
        return self.embedding_dim
