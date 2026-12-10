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
├── prompts/                  # un .md por prompt completo: --prompt X usa prompts/X.md (json/X.md para salida JSON)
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
ollama pull qwen2.5:3b-instruct-q4_K_M    # modelo de referencia
ollama pull llama3.2:3b && ollama pull qwen2.5:7b   # comparación de modelos
```

Alternativa sin uv: `pip install -r requirements.txt && pip install -e .`

Copiar `questions.json` y `contexts.json` en `data/raw/` y ejecutar en orden:

```bash
uv run python scripts/processing/prepare_splits.py
uv run python scripts/experiments/llm_norag.py --prompt zeroshot --output text   # sin recuperación (sin RAG)
uv run python scripts/experiments/retrieval_eval.py --retrievers bm25 dense      # solo recuperación
uv run python scripts/experiments/llm_rag.py --retriever bm25 --k 3              # RAG
uv run python scripts/experiments/llm_agent.py                                   # agente (TODO)
```

Todos los scripts aceptan `--model`, `--split {dev,test}` y `--limit N` para iteraciones rápidas; los que generan respuestas aceptan además `--output {text,parser,structured}`. Los resultados se comparan en `notebooks/compare.ipynb`.

## Experimentos

### Datos

350 preguntas en inglés, clasificadas según qué campos son `null` (análisis completo en `notebooks/eda.ipynb`):

| Tipo | `answer` | `context` | Comportamiento esperado | Nº |
|---|---|---|---|---|
| internal | ✓ | ✓ | responder con la colección interna | 250 (71,4 %) |
| external | ✓ | null | responder con fuentes externas (web) | 50 (14,3 %) |
| unanswerable | null | null | abstenerse | 50 (14,3 %) |

- **Preguntas:** las *unanswerable* son en su mayoría frases sin contenido factual ("!!", "..."); las *external* tratan sobre hechos recientes que no están en la colección. Sin búsqueda externa, el techo teórico es del 85,7 %.
- **Respuestas:** mediana de 2 palabras (75 % ≤ 3; 28 % con dígitos), lo que justifica *exact match* y F1 de tokens.
- **Colección:** 20 233 párrafos de 477 artículos (117 palabras de media), usados directamente como chunks. Solo 250 (1,2 %) son de referencia y cada uno responde a una única pregunta.
- **Partición** estratificada por tipo (semilla 42): **train** 35 (ejemplos *few-shot* y calibración de umbrales), **dev** 157 (conjunto de validación: comparación y selección de propuestas) y **test** 158 (evaluación final del enfoque elegido).

### Métricas

- **Respuestas:** *exact match* y F1 de tokens tras normalización (evaluación oficial de SQuAD v2). Al ser respuestas cerradas de pocas palabras, las métricas clásicas son adecuadas; se desglosan por tipo de pregunta para ver en qué casos falla el sistema. <!-- TODO: factual correctness con LLM-as-a-judge sobre una muestra para cuantificar paráfrasis correctas penalizadas por exact match -->
- **Abstención:** precisión, *recall* y F1 tomando "abstenerse" como clase positiva, y cobertura (fracción de preguntas respondidas).
- **Recuperación:** Hit Rate@K y MRR sobre las preguntas con chunk de referencia (más NDCG@K). Al haber un único chunk relevante por pregunta, Recall@K equivale a Hit Rate@K y MAP a MRR, y Precision@K no aporta información adicional. Al disponer de chunks etiquetados, se prefieren estas métricas a *context precision/recall* de Ragas.
- **Componentes:** EM cuando el chunk correcto está en el contexto (`em_given_hit`, calidad de la generación) y cuando no (`em_given_miss`, conocimiento interno), para localizar si falla la recuperación o la generación. Como aproximación de *faithfulness* para respuestas cortas, fracción de respuestas que aparecen en los chunks recuperados (`answer_in_context`). *Answer relevancy* no se usa porque no es informativa con respuestas de pocas palabras.
- **Coste:** tiempo de recuperación y construcción del contexto, latencia de generación, tokens de entrada (coste del *prefill*) y de salida (coste del *decode*) y nº de llamadas al LLM por pregunta.

### Propuestas

| Propuesta | Descripción | Código |
|---|---|---|
| Sin RAG | Modelo de lenguaje sin recuperación: prompts zero-shot, zero-shot con abstención, few-shot (6 ejemplos de train con la proporción real de abstención) y chain-of-thought. Cada prompt es un `.md` completo en `prompts/` | `llm_norag.py` |
| Salidas | Texto libre vs. *output parser* (JSON validado con Pydantic) vs. salida estructurada (decodificación restringida) | `--output` |
| Modelos | qwen2.5 3B (referencia) frente a llama3.2 3B (otra familia, mismo tamaño) y qwen2.5 7B (misma familia, más del doble de tamaño), todos instruct con cuantización q4_K_M | `--model` |
| Selección de candidatos | Recuperación léxica (BM25), densa (bi-encoder), búsqueda híbrida en paralelo (RRF) y en cascada (*reranking* con cross-encoder) | `retrieval_eval.py` |
| RAG | Top-k chunks como fuentes numeradas + generación con abstención; umbral de relevancia para filtrar candidatos | `llm_rag.py` |
| Agente | *Routing*: colección interna → búsqueda web → abstención | `llm_agent.py` |

### Resultados

Resultados en **dev** (157 preguntas) con `temperature=0` (resultados deterministas). Salvo que se indique otro, el modelo es `qwen2.5:3b-instruct-q4_K_M`. <!-- TODO S4/S5: añadir agente, LLM-as-a-judge y evaluación final en test -->

| Propuesta | EM | F1 | EM con resp. | EM internal | EM external | EM unanswerable | F1 abst. | Cobertura | Latencia (s) | Tokens entrada |
|---|---|---|---|---|---|---|---|---|---|---|
| Sin RAG · zero-shot · texto | 0,127 | 0,179 | 0,127 | 0,116 | 0,182 | 0,130 | 0,207 | 0,962 | 0,54 | 101 |
| Sin RAG · zero-shot con abstención · texto | 0,223 | 0,266 | 0,090 | 0,089 | 0,091 | 1,000 | 0,383 | 0,382 | 0,53 | 150 |
| Sin RAG · few-shot equilibrado (4 aleatorios de train: 2 + 2, como turnos) · texto | 0,191 | 0,216 | 0,082 | 0,071 | 0,136 | 0,826 | 0,292 | 0,318 | 0,51 | 243 |
| Sin RAG · few-shot realista (6 de train: 4 int. + 1 ext. + 1 unans., en el prompt) · texto | 0,223 | 0,242 | 0,090 | 0,098 | 0,045 | 1,000 | 0,336 | 0,274 | 0,50 | 257 |
| Sin RAG · chain-of-thought con abstención · texto | 0,255 | 0,309 | 0,134 | 0,116 | 0,227 | 0,957 | 0,444 | 0,516 | 4,15 | 187 |
| Sin RAG · zero-shot con abstención · estructurada | 0,217 | 0,238 | 0,082 | 0,080 | 0,091 | 1,000 | 0,326 | 0,248 | 0,68 | 149 |
| Sin RAG · zero-shot con abstención · texto · **llama3.2 3B** | 0,261 | 0,308 | 0,149 | 0,116 | 0,318 | 0,913 | **0,539** | 0,650 | 0,53 | 161 |
| Sin RAG · zero-shot con abstención · texto · **qwen2.5 7B** | **0,280** | **0,322** | **0,157** | **0,125** | **0,318** | 1,000 | 0,489 | 0,548 | 1,11 | 150 |

**Sin recuperación.** 
- **Conocimiento interno insuficiente:** el modelo acierta como mucho el 11,6 % de las preguntas *internal*. Ningún prompt lo mejora: los datos concretos de Wikipedia no están en un modelo de 3B, lo que motiva la recuperación.
- **Abstención (zero-shot):** sin instrucciones de abstención responde al 96 % de las preguntas e inventa respuestas incluso para entradas sin contenido. Al permitirle abstenerse detecta el 100 % de las preguntas sin respuesta, pero se vuelve excesivamente conservador (cobertura 0,38 frente a 0,85 ideal) y renuncia a 5 respuestas correctas. El EM global sube de 0,127 a 0,223 solo por las abstenciones correctas, por lo que debe leerse junto al EM sobre preguntas con respuesta.
- **Few-shot:** con ejemplos equilibrados (2 con respuesta y 2 con abstención) el modelo se abstiene aún más (cobertura 0,32) y detecta menos preguntas sin respuesta, con un 62 % más de tokens de entrada. Los ejemplos transmiten una proporción de abstención (50 %) muy superior a la real (15 %) y el modelo la imita. Por ello se sustituyen por 6 ejemplos de train elegidos a mano con la proporción real (4 *internal*, 1 *external*, 1 *unanswerable*) e incluidos en el propio prompt (`prompts/fewshot.md`). Con ellos vuelve a detectar todas las preguntas sin respuesta (EM 0,223, igual que zero-shot con abstención), lo que confirma el sesgo de proporción. Sin embargo, no mejora al zero-shot: responde aún menos (43 preguntas frente a 60) con 107 tokens más. Es el sistema más selectivo (acierta el 28 % de lo que responde, frente al 20 % y el 11 %): la prudencia no viene de los ejemplos sino de que el modelo no conoce los datos, y ningún prompt lo compensa.
- **Chain-of-thought:** es la mejor estrategia sin recuperación. Mantiene los aciertos del zero-shot y detecta 22 de 23 preguntas sin respuesta (F1 de abstención 0,44): razonar le permite evaluar su conocimiento antes de decidir si responde. A cambio, multiplica por 8 la latencia y por 11 los tokens generados.
- **Salida estructurada:** con el mismo prompt, la decodificación restringida no mejora al texto libre. El modelo se abstiene más (cobertura 0,25) y es un 28 % más lenta; su ventaja es garantizar el formato, no la calidad.
- **Modelos:** con el mismo prompt (zero-shot con abstención), se varía un solo factor cada vez respecto a qwen2.5 3B: la familia (llama3.2 3B, mismo tamaño) y el tamaño (qwen2.5 7B, misma familia). A igual tamaño y latencia, llama3.2 está mucho mejor calibrado: se abstiene menos sin motivo (cobertura 0,65) y logra el mejor F1 de abstención (0,54), a costa de 2 preguntas sin respuesta no detectadas. El modelo de 7B obtiene el mejor EM global (0,280) y con respuesta (21 aciertos frente a 12) con el doble de latencia, y supera a qwen2.5 3B con chain-of-thought siendo casi 4 veces más rápido: para este problema, un modelo mayor rinde más que hacer razonar a uno pequeño. Aun así, ningún modelo supera el 12,5 % en las preguntas *internal*: la recuperación es imprescindible.

**Recuperación** (112 preguntas *internal* de dev, con un único chunk de referencia; sin LLM, `retrieval_eval.py`):

| Recuperador | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | ms/consulta |
|---|---|---|---|---|---|---|
| BM25 (léxica) | 0,804 | 0,884 | 0,938 | 0,991 | 0,863 | 17 |
| Densa (bi-encoder `all-mpnet-base-v2`) | 0,741 | 0,920 | 0,946 | 0,955 | 0,823 | 3 |
| Híbrida en paralelo (BM25 + densa, RRF) | 0,848 | 0,929 | 0,982 | 0,991 | 0,898 | 22 |
| **Cascada: BM25 → *reranking* con cross-encoder** | **0,946** | **0,982** | **0,991** | **0,991** | **0,966** | 62 |
| Cascada: híbrida → *reranking* con cross-encoder | 0,946 | 0,982 | 0,982 | 0,991 | 0,965 | 63 |

- **Léxica frente a densa:** BM25 sitúa mejor el chunk correcto en primera posición (Hit@1 0,80 frente a 0,74), porque las preguntas reutilizan nombres propios, fechas y términos literales del párrafo. La densa recupera más en el top 3 (0,92), pero falla cuando la respuesta depende de una palabra exacta.
- **Híbrida:** RRF combina ambos rankings y mejora a cada uno por separado (MRR 0,90), pero el cambio decisivo es el *reranking*.
- **Cascada:** el cross-encoder lee pregunta y párrafo juntos y reordena los 20 primeros candidatos: el chunk correcto queda primero en el 94,6 % de los casos. Partir de BM25 o de la híbrida da el mismo resultado, así que se elige **BM25 → *reranking***, más simple y sin índice denso (62 ms por consulta).
- **Umbral de relevancia:** la puntuación top-1 del cross-encoder separa bien los tipos de pregunta (medianas: *internal* +6,0, *external* −4,7, *unanswerable* −3,9). Con umbral 0 se descartan 21 de 23 preguntas sin respuesta y 19 de 22 *external*, y solo se pierden 2 *internal*. Con BM25 no hay umbral útil: las *external* puntúan tan alto como las *internal*.

**RAG** (recuperador BM25 → *reranking*, prompt `rag.md`, salida en texto):

| Propuesta | EM | F1 | EM con resp. | EM internal | EM external | EM unanswerable | F1 abst. | Cobertura | `em_given_hit` | `answer_in_context` | Llamadas LLM | Tokens entrada | Tiempo total (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RAG · k = 1 | 0,611 | 0,675 | 0,582 | 0,696 | 0,000 | 0,783 | 0,486 | 0,675 | 0,736 | 0,972 | 1,00 | 357 | 1,28 |
| RAG · k = 3 | 0,567 | 0,638 | 0,507 | 0,607 | 0,000 | 0,913 | 0,488 | 0,599 | 0,618 | 0,936 | 1,00 | 733 | 1,83 |
| RAG · k = 3 · umbral 0 | 0,573 | 0,639 | 0,507 | 0,607 | 0,000 | 0,957 | 0,500 | 0,586 | 0,618 | 0,935 | 0,73 | 532 | 0,40* |
| RAG · k = 1 · umbral 0 | 0,637 | 0,696 | 0,582 | 0,696 | 0,000 | 0,957 | 0,557 | 0,643 | 0,736 | 0,970 | 0,73 | 258 | 0,83 |
| RAG · k = 1 · umbral 0 · **llama3.2 3B** | 0,656 | 0,730 | 0,612 | 0,732 | 0,000 | 0,913 | **0,600** | **0,701** | 0,774 | 0,945 | 0,73 | 263 | 0,96 |
| RAG · k = 1 · umbral 0 · **qwen2.5 7B** | **0,669** | **0,741** | **0,619** | **0,741** | 0,000 | 0,957 | 0,595 | 0,675 | **0,783** | 0,972 | 0,73 | 258 | 1,94 |

\* Medida atípica: con las mismas llamadas y más tokens que k = 1 · umbral 0 no puede ser más rápida; los tiempos en el portátil varían con la carga del sistema, por lo que el coste se compara sobre todo con llamadas y tokens.

**Con recuperación.**
- **La recuperación resuelve el problema del conocimiento:** con el mismo modelo de 3B, el EM en las preguntas *internal* pasa de 0,089 a 0,696 (de 10 a 78 aciertos). Sin RAG el modelo no conocía los datos; con el párrafo delante, solo tiene que extraerlos.
- **Más contexto empeora la respuesta:** con k = 3 el chunk correcto está presente más a menudo (Hit@3 0,98 frente a 0,95), pero `em_given_hit` cae de 0,74 a 0,62. Los párrafos adicionales son parecidos pero no contienen la respuesta, y el modelo duda y se abstiene: lo hace en 19 preguntas teniendo el párrafo correcto, frente a 8 con k = 1. Además duplica los tokens de entrada. Con un recuperador que acierta en primera posición el 95 % de las veces, k = 1 es la mejor opción.
- **El umbral filtra antes de generar:** con umbral 0, el 27 % de las preguntas se abstienen sin llamar al LLM. Se mantiene el EM con respuesta, se detectan 4 preguntas sin respuesta más (22 de 23) y se reducen en un 27 % las llamadas y en un 28 % los tokens de entrada. Es la mejor configuración con qwen2.5 3B (EM 0,637).
- **Modelos con RAG:** las diferencias se reducen mucho respecto al escenario sin recuperación: 100, 103 y 105 aciertos de 157 para qwen2.5 3B, llama3.2 3B y qwen2.5 7B. Con el contexto disponible la tarea pasa a ser de extracción, que un modelo pequeño resuelve bien. El modelo de 7B es el mejor en calidad (EM 0,669, `em_given_hit` 0,78) pero tarda más del doble. llama3.2 3B queda muy cerca (EM 0,656) con el mismo coste que qwen2.5 3B, la mayor cobertura y el mejor F1 de abstención, aunque reformula algo más (`answer_in_context` 0,945).
- **Dónde falla ahora el sistema:** con k = 1 la recuperación falla solo en 6 de 112 preguntas *internal* (`em_given_miss` = 0: sin el párrafo correcto nunca acierta). De los 28 fallos de generación con qwen2.5 3B, 15 son respuestas correctas que EM penaliza (`Pope Benedict XVI` frente a `Benedict XVI`, `25` frente a `Twenty-five`), 8 son abstenciones teniendo el párrafo y solo 5 son respuestas realmente incorrectas. `answer_in_context` ≈ 0,97 indica que el modelo extrae en lugar de inventar. Para medir la calidad real se añadirá una evaluación con LLM-as-a-judge.
- **Preguntas *external*:** EM 0 en todas las configuraciones, como es de esperar: la colección no contiene la respuesta y el umbral hace que el sistema se abstenga. Es el hueco que cubre el agente con búsqueda web.

TODO: agente, LLM-as-a-judge y justificación del enfoque elegido con la evaluación final en test.