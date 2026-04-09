"""
Módulo de formatação de resultados de busca para o MCP
"""
from pathlib import Path
from urllib.parse import quote
from typing import Dict, Any, List

VIDEOS_DIR = Path("./data/videos").resolve()


def _osc8_link(url: str, text: str) -> str:
    """Cria um hiperlink clicável no terminal via OSC 8 (abre fora do VS Code)."""
    return f"\033]8;;{url}\033\\{text}\033]8;;\033\\"


def format_search_result(result: Dict[str, Any], rank: int) -> str:
    """
    Formata um resultado de busca individual
    
    Args:
        result: Dicionário com o resultado (text, score, metadata)
        rank: Posição do resultado (1-based)
        
    Returns:
        String formatada em markdown
    """
    metadata = result.get("metadata", {})
    text = result.get("text", "")
    score = result.get("score", 0.0)
    
    source_type = metadata.get("source_type", "unknown")
    source_file = metadata.get("source_file", "N/A")
    
    # Cabeçalho com ranking e score
    output = f"### #{rank} (relevância: {score:.1%})\n\n"
    
    # Informação da fonte
    if source_type == "video":
        timestamp_start = metadata.get("timestamp_start", "N/A")
        timestamp_end = metadata.get("timestamp_end", "N/A")

        # Converte timestamp HH:MM:SS.xx para segundos para o link
        def ts_to_seconds(ts: str) -> int:
            try:
                parts = ts.split(":")
                h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
                return int(h * 3600 + m * 60 + s)
            except Exception:
                return 0

        video_path = VIDEOS_DIR / source_file
        encoded_path = quote(str(video_path), safe="/:")
        seconds = ts_to_seconds(timestamp_start)
        video_link = f"file://{encoded_path}#t={seconds}"

        # Duas primeiras linhas do conteúdo
        preview = " ".join(text.split()[:30]).rstrip(",. ") + "..."

        output += f"**📹 {source_file}**\n"
        output += f"⏱️ `{timestamp_start}` → `{timestamp_end}` | {_osc8_link(video_link, '▶ Abrir vídeo no timestamp')}\n\n"
        output += f"> {preview}\n\n"

    elif source_type == "pdf":
        page_number = metadata.get("page_number", "N/A")
        preview = " ".join(text.split()[:30]).rstrip(",. ") + "..."

        output += f"**📄 {source_file}** — página {page_number}\n\n"
        output += f"> {preview}\n\n"

    output += "---\n"
    
    return output


def format_search_results(results: List[Dict[str, Any]], query: str) -> str:
    """
    Formata todos os resultados de uma busca
    
    Args:
        results: Lista de resultados
        query: Query original
        
    Returns:
        String formatada em markdown com todos os resultados
    """
    if not results:
        return f"❌ **Nenhum resultado encontrado para:** \"{query}\"\n\nTente reformular sua busca ou use termos diferentes."
    
    output = f"# 🎓 Resultados da Busca: \"{query}\"\n\n"
    output += f"Encontrados **{len(results)}** resultados relevantes:\n\n"
    output += "=" * 70 + "\n\n"
    
    for i, result in enumerate(results, start=1):
        output += format_search_result(result, i)
    
    # Resumo final
    output += "\n---\n\n"
    output += "### 💡 Dicas:\n"
    output += "- Para vídeos, navegue até o timestamp indicado para ver a explicação completa\n"
    output += "- Para PDFs, consulte a página indicada no material original\n"
    output += "- Use buscas mais específicas para resultados mais precisos\n"
    
    return output


def format_collection_stats(stats: Dict[str, Any]) -> str:
    """
    Formata estatísticas da collection
    
    Args:
        stats: Dicionário com estatísticas
        
    Returns:
        String formatada
    """
    output = "# 📊 Estatísticas da Base de Conhecimento\n\n"
    
    total = stats.get("total_documents", 0)
    collection_name = stats.get("collection_name", "N/A")
    
    output += f"**Collection:** `{collection_name}`\n"
    output += f"**Total de documentos indexados:** {total}\n\n"
    
    return output


def format_sources_list(videos: List[str], pdfs: List[str]) -> str:
    """
    Formata lista de fontes indexadas
    
    Args:
        videos: Lista de nomes de arquivos de vídeo
        pdfs: Lista de nomes de arquivos PDF
        
    Returns:
        String formatada
    """
    output = "# 📚 Fontes Indexadas\n\n"
    
    output += f"## 📹 Vídeos ({len(videos)})\n\n"
    if videos:
        for video in videos:
            output += f"- `{video}`\n"
    else:
        output += "_Nenhum vídeo indexado_\n"
    
    output += f"\n## 📄 PDFs ({len(pdfs)})\n\n"
    if pdfs:
        for pdf in pdfs:
            output += f"- `{pdf}`\n"
    else:
        output += "_Nenhum PDF indexado_\n"
    
    return output


def format_error(error_message: str) -> str:
    """
    Formata mensagem de erro
    
    Args:
        error_message: Mensagem de erro
        
    Returns:
        String formatada
    """
    return f"❌ **Erro:** {error_message}\n\nSe o problema persistir, verifique os logs do servidor."
