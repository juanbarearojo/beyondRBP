# ANTRAG

ANTRAG es un framework de experimentación para fact-checking con estrategias multiagente basadas en LLM.

Este repositorio reúne el código fuente, los scripts de ejecución y los notebooks de análisis usados para experimentar con sistemas de verificación automática de afirmaciones.

## Qué incluye

- Pipelines de ejecución sobre datasets en formato JSONL.
- Estrategias de decisión como Naive, Fuzzy Fusion y LangGraph.
- Adaptadores para proveedores LLM como DeepSeek, Gemini, Kimi y OpenAI.
- Scripts para preparar y ejecutar experimentos sobre datasets de fact-checking.
- Notebooks de análisis para Climate-FEVER, SciFact, HealthVer y PUBHEALTH.

## Estructura principal

```text
ANTRAG/
  scripts/
    run_experiment.py
  src/
    core.py
    llm_setup.py
    strategies/
  analisis/
    climate_fever/
    fuzzy/
    langgraph/
    scifact/
  requirements.txt
```

## Requisitos

- Python 3.10+
- Dependencias listadas en `requirements.txt`

Instalación:

```bash
pip install -r requirements.txt
```

## Configuración de proveedor LLM

El módulo `src/llm_setup.py` soporta estos proveedores:
- `deepseek`
- `gemini`
- `kimi`
- `openai`

Variables de entorno mínimas:

PowerShell:

```powershell
$env:LLM_PROVIDER = "kimi"
$env:LLM_API_KEY = "tu_api_key"
```

Alternativas por proveedor:
- `DEEPSEEK_API_KEY`
- `GEMINI_API_KEY`
- `OPENAI_API_KEY`
- `MOONSHOT_API_KEY` (para Kimi)

Opcionales:

```powershell
$env:LLM_MODEL = "kimi-k2.5"
$env:LLM_API_BASE = "https://api.moonshot.ai/v1"
```

## Datasets

Los experimentos pueden ejecutarse sobre datasets como:
- SciFact
- Climate-FEVER
- HealthVer
- PUBHEALTH

## Ejecutar un experimento

Script principal:

```bash
python scripts/run_experiment.py
```

Antes de ejecutarlo, ajusta en `scripts/run_experiment.py`:
- `SELECTED_OPTION` (estrategia)
- `DATA_PATH` (dataset)
- `PROVIDER`, `MODEL`, `TEMPERATURE`, `MAX_TOKENS`
- `MAX_WORKERS`

### Estrategias disponibles

1. `NaiveStrategy`
2. `FuzzyFusionStrategy`
3. `LangGraphFactCheckStrategy`
4. `LangGraphClosedMinimalStrategy`

## Salidas

Los resultados se guardan en carpetas del tipo:

```text
output/<estrategia>/<provider>/
  preds2.jsonl
  metrics.txt
  metrics.json
  experiment.log
```

## Notas

- La carpeta `analisis/` contiene notebooks para explorar resultados y comparar estrategias.
- Esta carpeta está preparada para ser subida a GitHub como un repositorio de código y experimentación.
