# 🎓 AulaSearch - Base de Conhecimento Pesquisável para Aulas em Vídeo

Sistema de RAG (Retrieval-Augmented Generation) local para indexação semântica de vídeos e PDFs do curso **"Mastering IA"** da Alura.

## 📋 Visão Geral

AulaSearch permite realizar buscas semânticas em aulas de vídeo (MP4) e materiais complementares (PDF) usando processamento 100% local. Ao buscar por conceitos como *"onde é explicada a arquitetura RAG?"*, o sistema retorna:

- ✅ Trecho de texto relevante da transcrição ou PDF
- ✅ Nome do arquivo fonte (vídeo ou PDF)
- ✅ **Timestamp exato** do vídeo (ex: `00:12:34.56`)
- ✅ **Página** do PDF onde o conceito aparece

### 🎯 Características Principais

- **🔒 100% Local e Privado**: Nenhum dado sai da sua máquina
- **🎤 Transcrição de Alta Precisão**: WhisperX com word-level timestamps
- **🔍 Busca Semântica**: Sentence-transformers (all-MiniLM-L6-v2)
- **💾 Armazenamento Vetorial**: ChromaDB persistente
- **🤖 Integração MCP**: Use diretamente no Claude Desktop ou VSCode
- **⚡ Performance**: Busca < 2s em collections de 50+ vídeos

---

## 🚀 Instalação

### Pré-requisitos

- **Python 3.10+**
- **ffmpeg** (necessário para WhisperX)
- **macOS, Linux ou Windows**

### 1. Clonar o Repositório

```bash
cd ~/Documents/Jeff/Projetos
# Ou navegue até o diretório existente:
cd AulaSearch
```

### 2. Instalar ffmpeg

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install ffmpeg
```

**Windows:**
```bash
# Usar Chocolatey
choco install ffmpeg

# Ou baixar de: https://ffmpeg.org/download.html
```

### 3. Criar Ambiente Virtual e Instalar Dependências

```bash
# Criar ambiente virtual
python3 -m venv venv

# Ativar ambiente virtual
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Instalar dependências
pip install --upgrade pip
pip install -r requirements.txt
```

⏱️ **Tempo estimado**: 5-10 minutos (download de modelos durante primeira execução)

### 4. Configurar Variáveis de Ambiente (Opcional)

```bash
# Copiar template de configuração
cp .env.example .env

# Editar .env se necessário (valores padrão já funcionam)
nano .env
```

**Principais configurações em `.env`:**
- `WHISPER_MODEL`: Modelo de transcrição (`tiny`, `base`, `small`, `medium`)
- `WHISPER_DEVICE`: Device (`cpu`, `cuda`, `mps` para Apple Silicon)
- `CHUNK_SIZE`: Tamanho dos chunks (padrão: 512 tokens)
- `SEARCH_TOP_K`: Número de resultados (padrão: 10)

---

## 📂 Preparar Seus Dados

### Estrutura de Diretórios

```
AulaSearch/
├── data/
│   ├── videos/          # Coloque seus MP4s aqui
│   │   ├── aula_01_introducao.mp4
│   │   ├── aula_02_rag_architecture.mp4
│   │   └── ...
│   ├── pdfs/           # Coloque seus PDFs aqui
│   │   ├── apostila_modulo_01.pdf
│   │   ├── slides_rag.pdf
│   │   └── ...
│   ├── transcripts/    # Gerado automaticamente
│   └── chromadb/       # Banco vetorial (gerado automaticamente)
```

### Copiar Seus Arquivos

```bash
# Vídeos
cp ~/Downloads/curso_alura/*.mp4 data/videos/

# PDFs
cp ~/Downloads/curso_alura/*.pdf data/pdfs/
```

---

## 🔄 Uso do Sistema

### 1. Ingestão de Dados (Indexação)

#### Processar Vídeos e PDFs (Primeira Vez)

```bash
python ingest.py
```

**O que acontece:**
1. ✅ Transcreve vídeos com WhisperX (word-level timestamps)
2. ✅ Extrai texto dos PDFs preservando número de página
3. ✅ Divide em chunks semânticos (512 tokens + overlap 50)
4. ✅ Gera embeddings (sentence-transformers)
5. ✅ Indexa no ChromaDB

⏱️ **Tempo estimado**: ~2-5 min por vídeo de 30 min (CPU) | ~30s-1min (GPU/MPS)

#### Comandos Úteis de Ingestão

```bash
# Processar apenas vídeos de um diretório específico
python ingest.py --videos-dir /caminho/para/videos

# Processar apenas PDFs
python ingest.py --pdfs-dir /caminho/para/pdfs

# Forçar reindexação (mesmo que já processados)
python ingest.py --force-reindex

# Listar arquivos já indexados
python ingest.py --list

# Resetar toda a base (CUIDADO!)
python ingest.py --reset
```

### 2. Busca via CLI (Teste Rápido)

```bash
# Busca simples
python search_cli.py "o que é RAG?"

# Retornar mais resultados
python search_cli.py "embeddings" --top-k 15

# Buscar apenas em vídeos
python search_cli.py "arquitetura transformers" --tipo video

# Buscar apenas em PDFs
python search_cli.py "conceitos fundamentais" --tipo pdf
```

**Exemplo de Saída:**
```markdown
### 🔍 Resultado #1 (relevância: 94.3%)

**📹 Vídeo:** `aula_05_rag_architecture.mp4`
**⏱️ Timestamp:** `00:12:34.56` → `00:12:48.90`

**Conteúdo:**
> RAG, ou Retrieval-Augmented Generation, é uma arquitetura que combina 
> busca semântica com geração de linguagem natural. O sistema primeiro 
> recupera documentos relevantes de uma base de conhecimento...
```

### 3. Integração MCP (Claude Desktop / VSCode)

#### Configurar Claude Desktop

```bash
# Executar script de configuração (macOS)
./setup_mcp.sh
```

**Ou configurar manualmente:**

1. Abra o arquivo de configuração:
   ```bash
   # macOS
   nano ~/Library/Application\ Support/Claude/claude_desktop_config.json
   ```

2. Adicione o servidor AulaSearch:
   ```json
   {
     "mcpServers": {
       "aulasearch": {
         "command": "/caminho/completo/AulaSearch/venv/bin/python",
         "args": ["-m", "src.mcp.server"],
         "cwd": "/caminho/completo/AulaSearch",
         "env": {
           "PYTHONPATH": "/caminho/completo/AulaSearch"
         }
       }
     }
   }
   ```

3. **Reinicie o Claude Desktop** completamente (⌘Q no Mac)

#### Usar no Claude Desktop

Após reiniciar, pergunte ao Claude:

```
Liste as fontes indexadas no AulaSearch
```

```
Busque no curso sobre o que é RAG e como funciona
```

```
Onde é explicado sobre embeddings e sua aplicação em busca semântica?
```

O Claude usará automaticamente as ferramentas:
- `buscar_conteudo_curso` - Busca semântica
- `listar_fontes_indexadas` - Lista vídeos e PDFs
- `estatisticas_base_conhecimento` - Stats da collection

---

## 🛠️ Arquitetura Técnica

### Pipeline de Ingestão

```
[MP4] → WhisperX → Transcrição com timestamps
                     ↓
               [Chunker] → Chunks de 512 tokens
                     ↓
          [Sentence-Transformers] → Embeddings 384d
                     ↓
               [ChromaDB] → Armazenamento vetorial

[PDF] → PyMuPDF → Texto por página
                     ↓
               [Chunker] → Chunks de 512 tokens
                     ↓
          [Sentence-Transformers] → Embeddings 384d
                     ↓
               [ChromaDB] → Armazenamento vetorial
```

### Pipeline de Busca

```
Query do Usuário
      ↓
[Sentence-Transformers] → Embedding da query (384d)
      ↓
[ChromaDB] → Busca por similaridade de cosseno
      ↓
Top K resultados com metadados:
  - Texto do chunk
  - Arquivo fonte
  - Timestamp (vídeo) ou Página (PDF)
  - Score de relevância
```

### Estrutura de Metadados (ChromaDB)

**Vídeo:**
```json
{
  "source_type": "video",
  "source_file": "aula_05.mp4",
  "timestamp_start": "00:12:34.56",
  "timestamp_end": "00:12:48.90",
  "chunk_index": 15
}
```

**PDF:**
```json
{
  "source_type": "pdf",
  "source_file": "apostila_modulo_01.pdf",
  "page_number": 23,
  "chunk_index": 8
}
```

---

## 🧪 Testes e Validação

### Teste de Transcrição

```bash
# Processar um vídeo curto para testar
python -c "
from src.ingestion.video_processor import VideoProcessor
from pathlib import Path

processor = VideoProcessor()
result = processor.process_video(Path('data/videos/teste.mp4'))
print(f'Segmentos: {len(result[\"segments\"])}')
print(f'Texto completo: {len(result[\"full_text\"])} caracteres')
"
```

### Teste de Embeddings

```python
from src.vectorstore.embeddings import EmbeddingsGenerator

gen = EmbeddingsGenerator()
embedding = gen.generate_single_embedding("teste de embedding")
print(f"Dimensão: {embedding.shape}")  # Deve ser (384,)
```

### Teste de Busca

```bash
# Buscar conceito específico
python search_cli.py "transformer architecture" --top-k 3

# Verificar se timestamp bate com o vídeo real (tolerância ±5s)
```

---

## 📊 Performance e Otimização

### Tempos Médios (Apple M1, CPU)

| Operação | Tempo | Observação |
|----------|-------|------------|
| Transcrição (30 min vídeo) | 3-5 min | Modelo `base`, CPU |
| Transcrição (30 min vídeo) | ~1 min | Modelo `base`, MPS (GPU) |
| Extração PDF (50 páginas) | ~5s | PyMuPDF |
| Geração embeddings (100 chunks) | ~2s | Sentence-transformers |
| Busca (50 vídeos indexados) | <1s | ChromaDB |

### Otimizações Disponíveis

**1. Usar GPU/MPS (Apple Silicon):**
```bash
# Editar .env
WHISPER_DEVICE=mps
EMBEDDING_DEVICE=mps
```

**2. Modelo WhisperX mais leve:**
```bash
# .env
WHISPER_MODEL=tiny  # Mais rápido, menos preciso
```

**3. Ajustar chunk size:**
```bash
# .env
CHUNK_SIZE=256  # Chunks menores = mais chunks, busca mais granular
CHUNK_OVERLAP=25
```

---

## 🔧 Troubleshooting

### Erro: "ffmpeg not found"
```bash
# Instalar ffmpeg
brew install ffmpeg  # macOS
sudo apt install ffmpeg  # Linux
```

### Erro: "No module named 'whisperx'"
```bash
# Reinstalar dependências
pip install --force-reinstall -r requirements.txt
```

### Transcrição em idioma errado
```bash
# Verificar .env
WHISPER_LANGUAGE=pt  # Força português
```

### Busca retorna resultados irrelevantes
```bash
# 1. Verificar se houve indexação
python ingest.py --list

# 2. Aumentar chunk size para mais contexto
# Editar .env: CHUNK_SIZE=768

# 3. Reindexar
python ingest.py --force-reindex
```

### MCP Server não conecta no Claude Desktop
```bash
# 1. Verificar logs
tail -f aulasearch_mcp_server.log

# 2. Testar servidor manualmente
python -m src.mcp.server

# 3. Verificar caminho absoluto no config
cat ~/Library/Application\ Support/Claude/claude_desktop_config.json

# 4. Reiniciar Claude Desktop (⌘Q e reabrir)
```

---

## 📚 Exemplo de Workflow Completo

### Cenário: Indexar e Pesquisar Curso de 20 Vídeos

```bash
# 1. Preparar ambiente
source venv/bin/activate

# 2. Copiar arquivos
cp ~/Downloads/curso_mastering_ia/*.mp4 data/videos/
cp ~/Downloads/curso_mastering_ia/*.pdf data/pdfs/

# 3. Indexar tudo
python ingest.py

# Output esperado:
# Processando vídeos: 100%|████████| 20/20 [1:23:45<00:00, 4.19min/video]
# Processando PDFs: 100%|████████| 5/5 [00:23<00:00, 4.60s/pdf]
# Total de chunks adicionados: 1847
# Vídeos indexados: 20
# PDFs indexados: 5

# 4. Testar busca CLI
python search_cli.py "o que são large language models?"

# 5. Configurar MCP
./setup_mcp.sh

# 6. Usar no Claude Desktop
# Perguntar: "Busque no curso sobre fine-tuning de modelos"
```

---

## 🤝 Contribuindo

Este é um projeto pessoal para estudo. Sugestões e melhorias são bem-vindas!

### Roadmap Futuro

- [ ] Speaker diarization (identificar diferentes locutores)
- [ ] Sumarização automática de aulas
- [ ] Interface web (Streamlit)
- [ ] Suporte a múltiplos idiomas
- [ ] Indexação de frames de vídeo (busca visual)
- [ ] Fine-tuning do modelo de embeddings no domínio

---

## 📄 Licença

MIT License - Livre para uso pessoal e educacional

---

## 🙏 Tecnologias Utilizadas

- **WhisperX**: Transcrição de áudio
- **Sentence-Transformers**: Embeddings semânticos
- **ChromaDB**: Banco vetorial
- **PyMuPDF (fitz)**: Extração de PDFs
- **MCP (Model Context Protocol)**: Integração com Claude
- **Pydantic**: Validação e configuração
- **tqdm**: Progress bars

---

## 📧 Suporte

Para problemas ou dúvidas:
1. Verifique a seção [Troubleshooting](#-troubleshooting)
2. Consulte os logs: `aulasearch_ingest.log` e `aulasearch_mcp_server.log`
3. Abra uma issue no repositório (se aplicável)

---

**Desenvolvido com ❤️ para aprendizado em MLOps e RAG Systems**
