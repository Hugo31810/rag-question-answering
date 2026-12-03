# Generación de respuestas fundamentadas

Práctica obligatoria de Procesamiento del Lenguaje Natural II (Grado en Inteligencia Artificial, URJC).

**Autor:** Hugo Salvador Aizpún <!-- TODO: añadir pareja si la hay -->

## Índice

- [Descripción](#descripción)
- [Instalación](#instalación)
- [Experimentos](#experimentos)
  - [Datos](#datos)
  - [Métricas](#métricas)
  - [Propuestas](#propuestas)
  - [Resultados](#resultados)

## Descripción

Sistema que responde de forma **concisa** (pocas palabras) a preguntas factuales en inglés y **se abstiene** cuando no dispone de evidencia suficiente. Se comparan modelos de lenguaje sin recuperación con distintas técnicas de prompting, varios modelos, estrategias de selección de candidatos para generación aumentada por recuperación (RAG) sobre una colección interna de párrafos de Wikipedia (variante de SQuAD v2) y un flujo agéntico con búsqueda web como herramienta.

La estructura sigue el proyecto de ejemplo de la asignatura ([llm-project-example](https://github.com/madrueno/llm-project-example)):

```bash
.
├── data/
│   ├── raw/                  # questions.json y contexts.json (proporcionados)
│   ├── interim/              # caché de embeddings de los chunks
│   └── processed/            # particiones train/dev/test
├── notebooks/
│   ├── eda.ipynb             # análisis exploratorio
│   ├── compare.ipynb         # tabla comparativa en dev
│   └── best.ipynb            # evaluación final en test
├── prompts/                  # plantillas de prompts: rol, tarea y restricciones
├── results/                  # predicciones por experimento: results/<experimento>/<split>.csv
├── scripts/
│   ├── processing/           # prepare_splits.py
│   └── experiments/          # llm_norag.py, retrieval_eval.py, llm_rag.py, llm_agent.py
└── src/rag_question_answering/
    ├── config.py             # rutas y modelos por defecto
    ├── dataset.py            # carga de datos y tipos de pregunta
    ├── evaluation.py         # métricas de respuesta, abstención, recuperación y coste
    ├── llm/                  # modelo generador vía Ollama (texto, output parser o salida estructurada)
    ├── prompting/            # construcción de prompts sin RAG y con RAG (contexto con fuentes)
    ├── retrieval/            # recuperación léxica (BM25), densa (bi-encoder), híbrida (RRF) y reranking
    └── agents/               # herramientas y flujo agéntico
```

## Instalación

Requisitos: Python 3.11–3.12, [uv](https://docs.astral.sh/uv/) y [Ollama](https://ollama.com/download).

```bash
uv sync --extra dev                       # entorno virtual + dependencias
ollama pull qwen2.5:3b-instruct-q4_K_M    # TODO: listar todos los modelos usados
```

Alternativa sin uv: `pip install -r requirements.txt && pip install -e .`

Copiar `questions.json` y `contexts.json` en `data/raw/` y ejecutar en orden:

```bash
python scripts/processing/prepare_splits.py
python scripts/experiments/llm_norag.py --prompt zeroshot              # sin recuperación (sin RAG)
python scripts/experiments/retrieval_eval.py --retrievers bm25 dense   # solo recuperación
python scripts/experiments/llm_rag.py --retriever bm25 --k 3           # RAG
python scripts/experiments/llm_agent.py                                # agente (TODO)
```

Todos los scripts aceptan `--model`, `--split {dev,test}` y `--limit N` para iteraciones rápidas; los que generan respuestas aceptan además `--output {text,parser,structured}`. Los resultados se comparan en `notebooks/compare.ipynb`.

## Experimentos

### Datos

<!-- TODO S1: completar con las cifras de eda.ipynb -->

Cada pregunta se clasifica según qué campos son `null`:

| Tipo | `answer` | `context` | Comportamiento esperado | Nº |
|---|---|---|---|---|
| internal | ✓ | ✓ | responder con la colección interna | TODO |
| external | ✓ | null | responder con fuentes externas (web) | TODO |
| adversarial | null | ✓ | abstenerse | TODO |
| unanswerable | null | null | abstenerse | TODO |

Partición estratificada por tipo (semilla 42): **train 10 %** (ejemplos *few-shot* y calibración de umbrales), **dev 45 %** (comparación y selección) y **test 45 %** (solo para el enfoque final).

### Métricas

- **Respuestas:** *exact match* y F1 de tokens tras normalización (evaluación oficial de SQuAD v2). Al ser respuestas cerradas de pocas palabras, las métricas clásicas son adecuadas; se desglosan por tipo de pregunta para ver en qué casos falla el sistema. <!-- TODO: LLM-as-a-judge sobre una muestra para cuantificar paráfrasis correctas penalizadas por exact match -->
- **Abstención:** precisión, *recall* y F1 tomando "abstenerse" como clase positiva, y cobertura (fracción de preguntas respondidas).
- **Recuperación:** Recall@k y MRR de la selección de candidatos sobre las preguntas con párrafo de referencia (hay un único chunk relevante por pregunta).
- **Coste:** latencia media, tokens de entrada (coste del *prefill*) y de salida (coste del *decode*) y nº de llamadas al LLM por pregunta.

### Propuestas

| Propuesta | Descripción | Código |
|---|---|---|
| Sin RAG | Modelo de lenguaje sin recuperación: prompts zero-shot, zero-shot con abstención, few-shot y chain-of-thought | `llm_norag.py` |
| Salidas | Texto libre vs. *output parser* (JSON validado con Pydantic) vs. salida estructurada (decodificación restringida) | `--output` |
| Modelos | TODO: 2-3 modelos de Ollama de distinto tamaño / cuantización | `--model` |
| Selección de candidatos | Recuperación léxica (BM25), densa (bi-encoder), búsqueda híbrida en paralelo (RRF) y en cascada (*reranking* con cross-encoder) | `retrieval_eval.py` |
| RAG | Top-k chunks como fuentes numeradas + generación con abstención; umbral de relevancia para filtrar candidatos | `llm_rag.py` |
| Agente | *Routing*: colección interna → búsqueda web → abstención | `llm_agent.py` |

### Resultados

<!-- TODO S4/S5: tabla de compare.ipynb (dev) y del mejor enfoque en test -->

| Propuesta | EM | F1 | F1 abst. | Hit Rate@1 | Latencia (s) | Tokens entrada |
|---|---|---|---|---|---|---|
| Sin RAG · zero-shot · texto (qwen2.5 3B) | 0,127 | 0,179 | 0,207 | — | 0,54 | 101 |
TODO: breve análisis y justificación del enfoque elegido.
