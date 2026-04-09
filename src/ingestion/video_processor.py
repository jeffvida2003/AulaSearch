"""
Módulo de processamento de vídeos usando OpenAI Whisper para transcrição
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any

import whisper

from src.config import get_settings

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Processador de vídeos com transcrição via OpenAI Whisper"""
    
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None
    ):
        """
        Inicializa o processador de vídeos
        
        Args:
            model_name: Modelo Whisper (tiny, base, small, medium, large-v2, large-v3)
            device: Device (cpu, cuda, mps)
            compute_type: Tipo de computação (int8, float16, float32)
            language: Código do idioma (pt, en, etc.)
        """
        settings = get_settings()
        self.model_name = model_name or settings.whisper_model
        self.device = device or settings.whisper_device
        self.language = language or settings.whisper_language
        
        logger.info(
            f"Inicializando OpenAI Whisper: model={self.model_name}, "
            f"device={self.device}, language={self.language}"
        )
        
        # Carrega o modelo do Whisper
        self.model = whisper.load_model(self.model_name, device=self.device)
        logger.info("Modelo Whisper carregado com sucesso")
    
    def transcribe_video(self, video_path: Path | str) -> Dict[str, Any]:
        """
        Transcreve um vídeo usando WhisperX
        
        Args:
            video_path: Caminho para o arquivo de vídeo MP4
            
        Returns:
            Dicionário com a transcrição completa:
            {
                "video_file": "aula_01.mp4",
                "language": "pt",
                "segments": [
                    {
                        "start": 0.5,
                        "end": 3.2,
                        "text": "Bem-vindo à aula sobre RAG",
                        "words": [
                            {"word": "Bem-vindo", "start": 0.5, "end": 1.0},
                            {"word": "à", "start": 1.0, "end": 1.1},
                            ...
                        ]
                    },
                    ...
                ],
                "full_text": "Bem-vindo à aula sobre RAG. ..."
            }
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")
        
        logger.info(f"Transcrevendo vídeo: {video_path.name}")
        
        # Transcreve usando Whisper
        logger.info("Executando transcrição...")
        result = self.model.transcribe(
            str(video_path),
            language=self.language,
            verbose=False,
            word_timestamps=True  # Tenta obter timestamps de palavras (quando possível)
        )
        
        # Monta o resultado final
        segments = result.get("segments", [])
        full_text = " ".join([seg.get("text", "").strip() for seg in segments])
        
        transcription = {
            "video_file": video_path.name,
            "language": result.get("language", self.language),
            "segments": segments,
            "full_text": full_text,
        }
        
        logger.info(
            f"Transcrição concluída: {len(segments)} segmentos, "
            f"{len(full_text)} caracteres"
        )
        
        return transcription
    
    def save_transcription(self, transcription: Dict[str, Any], output_path: Path | str):
        """
        Salva a transcrição em arquivo JSON
        
        Args:
            transcription: Dicionário com a transcrição
            output_path: Caminho para salvar o JSON
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(transcription, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Transcrição salva em: {output_path}")
    
    def load_transcription(self, json_path: Path | str) -> Dict[str, Any]:
        """
        Carrega uma transcrição de arquivo JSON
        
        Args:
            json_path: Caminho para o arquivo JSON
            
        Returns:
            Dicionário com a transcrição
        """
        json_path = Path(json_path)
        
        if not json_path.exists():
            raise FileNotFoundError(f"Arquivo de transcrição não encontrado: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            transcription = json.load(f)
        
        logger.info(f"Transcrição carregada de: {json_path}")
        return transcription
    
    def process_video(
        self,
        video_path: Path | str,
        force_retranscribe: bool = False
    ) -> Dict[str, Any]:
        """
        Processa um vídeo: transcreve e salva (ou carrega transcrição existente)
        
        Args:
            video_path: Caminho para o vídeo
            force_retranscribe: Se True, força nova transcrição mesmo que já exista
            
        Returns:
            Dicionário com a transcrição
        """
        video_path = Path(video_path)
        settings = get_settings()
        
        # Verifica se já existe transcrição
        transcript_path = settings.get_transcript_path(video_path.name)
        
        if transcript_path.exists() and not force_retranscribe:
            logger.info(f"Transcrição já existe: {transcript_path.name}")
            return self.load_transcription(transcript_path)
        
        # Transcreve o vídeo
        transcription = self.transcribe_video(video_path)
        
        # Salva a transcrição
        self.save_transcription(transcription, transcript_path)
        
        return transcription
