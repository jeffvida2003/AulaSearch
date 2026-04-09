#!/usr/bin/env python3
"""
Script CLI para busca semântica no AulaSearch

Uso:
    python search_cli.py "o que é RAG?"
    python search_cli.py "embeddings" --top-k 5
    python search_cli.py "arquitetura" --tipo video
    python search_cli.py "o que é IA?" --responder     # RAG completo com Gemma
"""
import argparse
import subprocess
import sys
from pathlib import Path

import requests

from src.config import get_settings
from src.vectorstore.chromadb_manager import ChromaDBManager
from src.mcp.formatters import format_search_results

VIDEOS_DIR = Path("./data/videos").resolve()


def abrir_video(result: dict) -> None:
    """Abre o vídeo no app padrão do sistema via `open` (macOS)."""
    metadata = result.get("metadata", {})
    source_file = metadata.get("source_file", "")
    if not source_file:
        print("\u274c Arquivo não encontrado nos metadados.")
        return
    video_path = VIDEOS_DIR / source_file
    if not video_path.exists():
        print(f"\u274c Arquivo não encontrado: {video_path}")
        return
    print(f"\u25b6 Abrindo: {source_file}")
    subprocess.run(["open", str(video_path)], check=False)


def expandir_query(query: str) -> str:
    """Usa o Gemma para gerar uma versão expandida/reformulada da query antes do embedding."""
    settings = get_settings()
    if not settings.lm_studio_url:
        return query
    prompt = f"""Reformule a pergunta abaixo em uma sentença técnica e detalhada sobre Inteligência Artificial,
para ser usada como query de busca em um banco vetorial de transcrições de aulas.
Retorne APENAS a query reformulada, sem explicações.

Pergunta original: {query}
Query reformulada:"""
    try:
        resp = requests.post(
            f"{settings.lm_studio_url}/chat/completions",
            json={
                "model": settings.lm_studio_llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 100,
                "stream": False,
            },
            timeout=30
        )
        resp.raise_for_status()
        expandida = resp.json()["choices"][0]["message"]["content"].strip()
        return expandida if expandida else query
    except Exception:
        return query


def gerar_resposta(query: str, results: list) -> str:
    """Envia os chunks recuperados + pergunta ao Gemma via LM Studio."""
    settings = get_settings()
    if not settings.lm_studio_url:
        return "⚠ LM Studio não configurado (lm_studio_url vazio no .env)"

    # Limita a 5 chunks e trunca cada texto para evitar exceder o contexto
    top = results[:5]
    context = "\n\n".join(
        f"[{r['metadata'].get('source_file','?')} | {r['metadata'].get('timestamp_start', r['metadata'].get('page_number',''))}]\n{r['text'][:600]}"
        for r in top
    )
    prompt = f"""Você é um assistente que responde perguntas com base em transcrições e materiais de aulas de IA.
Use APENAS as informações dos trechos abaixo para responder. Se não houver informação suficiente, diga isso claramente.
Responda em português, de forma clara e objetiva.

TRECHOS DAS AULAS:
{context}

PERGUNTA: {query}

RESPOSTA:"""

    try:
        resp = requests.post(
            f"{settings.lm_studio_url}/chat/completions",
            json={
                "model": settings.lm_studio_llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 600,
                "stream": False,
            },
            timeout=120
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"❌ Erro ao gerar resposta: {e}"


def main():
    """Função principal do CLI de busca"""
    parser = argparse.ArgumentParser(
        description="AulaSearch - Busca semântica em vídeos e PDFs do curso",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  # Busca simples
  python search_cli.py "o que é RAG?"
  
  # Busca retornando mais resultados
  python search_cli.py "embeddings" --top-k 15
  
  # Busca apenas em vídeos
  python search_cli.py "arquitetura" --tipo video
  
  # Busca apenas em PDFs
  python search_cli.py "conceitos básicos" --tipo pdf
        """
    )
    
    parser.add_argument(
        "query",
        type=str,
        help="Texto da busca (pergunta ou termos)"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Número de resultados a retornar (padrão: 3)"
    )
    
    parser.add_argument(
        "--tipo",
        type=str,
        choices=["video", "pdf"],
        help="Filtrar por tipo de fonte (video ou pdf)"
    )
    
    parser.add_argument(
        "--excluir",
        type=str,
        nargs="+",
        metavar="TERMO",
        help="Excluir resultados cujo nome de arquivo contenha estes termos (ex: hand-on business)"
    )

    parser.add_argument(
        "--expandir",
        action="store_true",
        help="Expandir a query com o Gemma antes de buscar (melhora a busca semântica)"
    )

    parser.add_argument(
        "--responder",
        action="store_true",
        help="Gerar resposta com o Gemma (RAG completo via LM Studio)"
    )

    args = parser.parse_args()
    
    try:
        print("\n" + "=" * 70)
        print("AulaSearch - Busca Semântica")
        print("=" * 70 + "\n")
        
        # Inicializa o ChromaDB Manager
        print("Carregando base de conhecimento...")
        db_manager = ChromaDBManager()
        
        # Mostra estatísticas
        stats = db_manager.get_collection_stats()
        print(f"✓ Base carregada: {stats['total_documents']} documentos indexados\n")
        
        # Realiza a busca
        search_query = args.query
        if args.expandir:
            print("🔍 Expandindo query com Gemma...")
            search_query = expandir_query(args.query)
            print(f"Query expandida: \"{search_query}\"\n")

        print(f"Buscando: '{search_query}' (top {args.top_k})")
        if args.tipo:
            print(f"Filtro: apenas {args.tipo}s")
        if args.excluir:
            print(f"Excluindo fontes com: {', '.join(args.excluir)}")
        print()
        
        results = db_manager.search(
            query=search_query,
            top_k=args.top_k,
            filter_source_type=args.tipo,
            exclude_sources=args.excluir
        )
        
        # Formata e exibe os resultados
        formatted = format_search_results(results, args.query)
        print(formatted)

        # Geração de resposta com Gemma (RAG completo)
        if args.responder and results:
            print("\n" + "=" * 70)
            print("💬 Resposta gerada pelo Gemma (LM Studio)")
            print("=" * 70)
            print("⏳ Gerando resposta...\n")
            resposta = gerar_resposta(args.query, results)
            print(resposta)
            print("=" * 70 + "\n")

        # Estatísticas da busca
        print("\n" + "=" * 70)
        print(f"Busca concluída: {len(results)} resultados encontrados")
        print("=" * 70 + "\n")

        # Prompt interativo para abrir vídeo externo
        video_results = [r for r in results if r.get("metadata", {}).get("source_type") == "video"]
        if video_results:
            try:
                escolha = input("Abrir vídeo? Digite o número (1-{}) ou Enter para sair: ".format(len(results))).strip()
                if escolha.isdigit():
                    idx = int(escolha) - 1
                    if 0 <= idx < len(results):
                        abrir_video(results[idx])
                    else:
                        print("Número fora do intervalo.")
            except (EOFError, KeyboardInterrupt):
                pass
        
    except KeyboardInterrupt:
        print("\n\nBusca interrompida pelo usuário")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Erro durante a busca: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
