"""
Configurações centralizadas do AulaSearch usando Pydantic Settings
"""
import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações do AulaSearch carregadas do .env ou valores padrão"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Diretórios de dados
    data_dir: Path = Field(default=Path("./data"), description="Diretório raiz de dados")
    videos_dir: Path = Field(default=Path("./data/videos"), description="Diretório de vídeos MP4")
    pdfs_dir: Path = Field(default=Path("./data/pdfs"), description="Diretório de PDFs")
    transcripts_dir: Path = Field(default=Path("./data/transcripts"), description="Diretório de transcrições")
    chromadb_dir: Path = Field(default=Path("./data/chromadb"), description="Diretório do ChromaDB")
    
    # Configurações do WhisperX
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v2", "large-v3"] = Field(
        default="base",
        description="Modelo WhisperX a utilizar"
    )
    whisper_language: str = Field(default="pt", description="Idioma para transcrição (pt = português)")
    whisper_device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Device para WhisperX (cpu, cuda, mps)"
    )
    whisper_compute_type: Literal["int8", "float16", "float32"] = Field(
        default="int8",
        description="Tipo de computação do WhisperX"
    )
    
    # Configurações de Embeddings
    embedding_model: str = Field(
        default="text-embedding-nomic-embed-text-v1.5",
        description="Modelo de embeddings (sentence-transformers ou LM Studio)"
    )
    embedding_device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Device para embeddings (ignorado quando lm_studio_url definido)"
    )
    lm_studio_url: str = Field(
        default="http://localhost:1234/v1",
        description="URL da API do LM Studio (vazio = usa sentence-transformers local)"
    )
    lm_studio_llm_model: str = Field(
        default="google/gemma-3-4b",
        description="Modelo LLM carregado no LM Studio para geração de respostas"
    )
    
    # Configurações de Chunking
    chunk_size: int = Field(default=512, description="Tamanho máximo do chunk em tokens", gt=0)
    chunk_overlap: int = Field(default=50, description="Overlap entre chunks em tokens", ge=0)
    
    # Configurações do ChromaDB
    chromadb_collection_name: str = Field(
        default="alura_mastering_ia_nomic",
        description="Nome da collection no ChromaDB"
    )
    search_top_k: int = Field(default=10, description="Número de resultados em busca", gt=0)
    
    # Configurações de Processamento
    num_workers: int = Field(default=4, description="Número de workers para processamento paralelo", gt=0)
    embedding_batch_size: int = Field(default=32, description="Batch size para embeddings", gt=0)
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Garantir que os diretórios existam
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Cria os diretórios necessários se não existirem"""
        for dir_path in [
            self.data_dir,
            self.videos_dir,
            self.pdfs_dir,
            self.transcripts_dir,
            self.chromadb_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @property
    def project_root(self) -> Path:
        """Retorna o diretório raiz do projeto"""
        return Path(__file__).parent.parent
    
    def get_transcript_path(self, video_filename: str) -> Path:
        """
        Retorna o caminho para o arquivo de transcrição JSON de um vídeo
        
        Args:
            video_filename: Nome do arquivo de vídeo (ex: aula_01.mp4)
            
        Returns:
            Path para o arquivo JSON (ex: data/transcripts/aula_01.json)
        """
        stem = Path(video_filename).stem
        return self.transcripts_dir / f"{stem}.json"


# Singleton de configurações
_settings: Settings | None = None


def get_settings() -> Settings:
    """
    Retorna a instância singleton de Settings
    
    Returns:
        Settings: Configurações do AulaSearch
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
