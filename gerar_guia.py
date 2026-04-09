#!/usr/bin/env python3
"""
Gera um guia de referência temático com base nas transcrições de todas as aulas.

Uso:
    python3 gerar_guia.py              # processa todas as aulas
    python3 gerar_guia.py --saida guia.txt   # salva em arquivo
"""
import argparse
import json
import sys
from pathlib import Path

import requests

from src.config import get_settings

TRANSCRIPTS_DIR = Path("./data/transcripts")
# Limite de caracteres por aula enviado ao Gemma (evita exceder contexto)
MAX_CHARS_PER_AULA = 4000


def chamar_gemma(prompt: str, settings) -> str:
    resp = requests.post(
        f"{settings.lm_studio_url}/chat/completions",
        json={
            "model": settings.lm_studio_llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 800,
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def resumir_aula(nome: str, texto: str, settings) -> str:
    amostra = texto[:MAX_CHARS_PER_AULA]
    prompt = f"""Analise o trecho abaixo de uma aula de Inteligência Artificial e extraia:
1. Tópicos principais abordados (lista curta)
2. Termos técnicos mencionados (apenas os relevantes)

Seja conciso. Use formato:
TÓPICOS: tópico1, tópico2, ...
TERMOS: termo1, termo2, ...

Aula: {nome}
Trecho:
{amostra}"""
    return chamar_gemma(prompt, settings)


def gerar_guia_final(resumos: list[dict], settings) -> str:
    bloco = "\n\n".join(
        f"[{r['nome']}]\n{r['resumo']}" for r in resumos
    )
    # Limita para não exceder contexto
    bloco = bloco[:12000]
    prompt = f"""Com base nos resumos de múltiplas aulas de IA abaixo, crie um GUIA DE REFERÊNCIA TEMÁTICO.

Organize por grandes temas (ex: Fundamentos de ML, NLP, LLMs, RAG, etc.).
Para cada tema liste: subtópicos e termos técnicos-chave.
Use formato claro com títulos e listas. Escreva em português.

RESUMOS DAS AULAS:
{bloco}

GUIA DE REFERÊNCIA:"""
    return chamar_gemma(prompt, settings)


def main():
    parser = argparse.ArgumentParser(description="Gera guia de referência temático das aulas")
    parser.add_argument("--saida", type=str, help="Arquivo de saída (padrão: exibe no terminal)")
    args = parser.parse_args()

    settings = get_settings()
    json_files = sorted(TRANSCRIPTS_DIR.glob("*.json"))

    if not json_files:
        print("Nenhuma transcrição encontrada em data/transcripts/")
        sys.exit(1)

    print(f"Encontradas {len(json_files)} aulas. Resumindo com Gemma...\n")

    resumos = []
    for i, path in enumerate(json_files, 1):
        nome = path.stem
        print(f"[{i:2}/{len(json_files)}] {nome[:70]}", end="", flush=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            texto = data.get("full_text", "")
            if not texto or len(texto.strip()) < 100:
                print(" — ignorado (sem texto)")
                continue
            resumo = resumir_aula(nome, texto, settings)
            resumos.append({"nome": nome, "resumo": resumo})
            print(" ✓")
        except Exception as e:
            print(f" ✗ ({e})")

    if not resumos:
        print("Nenhum resumo gerado.")
        sys.exit(1)

    print(f"\nGerando guia final com {len(resumos)} aulas...\n")
    guia = gerar_guia_final(resumos, settings)

    separador = "=" * 70
    saida = f"{separador}\nGUIA DE REFERÊNCIA — AULAS DE IA\n{separador}\n\n{guia}\n\n{separador}\n"

    if args.saida:
        Path(args.saida).write_text(saida, encoding="utf-8")
        print(f"Guia salvo em: {args.saida}")
    else:
        print(saida)


if __name__ == "__main__":
    main()
