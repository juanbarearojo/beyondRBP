# Índice de Análisis

Esta carpeta reúne los notebooks usados para explorar, depurar y comparar los resultados de los experimentos de fact-checking.

## Contenido

- `general/`
  - `basic.ipynb`: notebook base para pruebas rápidas y verificaciones iniciales.

- `fuzzy/`
  - `fuzzy_owa_arbiter_behavior_analysis.ipynb`: análisis de comportamiento de estrategias fuzzy, OWA, arbiter y agentes sobre distintos datasets.
  - `fuzzy_xgboost_model_analysis.ipynb`: estudio de modelos basados en fuzzy features, XGBoost, SHAP y LIME.

- `langgraph/`
  - `langgraph_pipeline_v2_debug.ipynb`: diagnóstico y depuración del pipeline v2.
  - `langgraph_pipeline_exhaustive_analysis.ipynb`: análisis exhaustivo del pipeline LangGraph.

- `climate_fever/`
  - `langgraph_closed_minimal_debug.ipynb`: depuración de la arquitectura cerrada mínima.

## Datasets cubiertos

Los notebooks incluyen análisis sobre:
- SciFact
- Climate-FEVER
- HealthVer
- PUBHEALTH

## Recomendación de uso

1. Empezar por `langgraph/langgraph_pipeline_exhaustive_analysis.ipynb` para una vista general del sistema.
2. Usar los notebooks de `fuzzy/` si el foco es el comportamiento de ensembles fuzzy.
3. Revisar `fuzzy/fuzzy_xgboost_model_analysis.ipynb` para comparar modelos basados en XGBoost y features textuales.
4. Consultar `climate_fever/langgraph_closed_minimal_debug.ipynb` para validar la arquitectura cerrada mínima.
