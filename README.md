# Malha Fiscal Inteligente do ISS

Projeto Integrador, Especialização em Ciência de Dados (UTFPR).

| Arquivo | Conteúdo |
|---|---|
| `gerar_base.py` | Gerador da base sintética (`python gerar_base.py dados 42`) |
| `malha_fiscal_iss.ipynb` | Notebook executado: EDA, indicadores, regras, anomalias, XGBoost, SHAP, ranking |
| `dados/` | Base sintética gerada (semente 42) |
| `resultados/` | Métricas, ranking de malha e figuras gerados pelo notebook |
| `relatorio_tecnico.docx` | Relatório técnico em Word |

## Base sintética (semente 42)

- 4.000 contribuintes, 24 competências (2024-01 a 2025-12), cerca de 2,1 milhões de NFS-e.
- 169 contribuintes (4,2%) com fraude injetada a partir de um mês aleatório, em 7 tipologias:
  A omissão de receita recebida por cartão/PIX, B PGDAS-D subdeclarado, C serviço a PJ sem nota,
  D falso local de incidência, E dedução inflada, F fuga de alíquota, G cancelamento indevido.
- Ruídos legítimos para gerar falsos positivos: atividade mista (comércio), obras em outros municípios,
  quedas reais de faturamento, inadimplência, defasagem entre cartão e nota.

| Tabela | Granularidade | Campos |
|---|---|---|
| `contribuintes.csv` | contribuinte | id, razão social fictícia, CNAE, item LC 116, regime, abertura, empregados, área |
| `nfse.csv.gz` | nota | prestador, competência, emissão, tomador (`PF`/`EXTERNO`/id), item, valor, deduções, alíquota, retenção, incidência, situação, ISS |
| `servicos_tomados.csv` | tomador × prestador × mês | valor declarado pelo tomador |
| `pgdas.csv` | contribuinte × mês (Simples) | receita de serviços e de comércio |
| `cartoes_pix.csv` | contribuinte × mês | recebimentos por cartão e PIX |
| `arrecadacao.csv` | contribuinte × mês | ISS declarado e pago |
| `rotulos.csv` | contribuinte | fraude, tipologias, intensidade, início (**usar só para avaliação/treino**) |

Todos os dados são fictícios. Para aplicar a uma base real anonimizada, basta montar as mesmas tabelas e colunas
(exceto `rotulos.csv`, que pode vir de autuações passadas) e executar o notebook.

## Como executar

```bash
pip install -r requirements.txt
python gerar_base.py dados 42      # opcional: a base já está em dados/
jupyter notebook malha_fiscal_iss.ipynb
```

## Painel Streamlit

O painel mostra a visão geral da base, os indicadores e regras de malha, o desempenho dos modelos,
o ranking da malha com filtros e a explicação SHAP de cada contribuinte.

```bash
pip install -r requirements.txt
python preparar_app.py     # refaz o pipeline do notebook e grava app_dados/ (cerca de 1 a 2 minutos)
streamlit run app.py       # abre em http://localhost:8501
```

| Arquivo | Conteúdo |
|---|---|
| `preparar_app.py` | Mesmo pipeline do notebook; grava indicadores, scores, métricas, curvas e valores SHAP em `app_dados/` |
| `app.py` | Painel em cinco páginas, com o tema padrão do Streamlit |
| `.streamlit/config.toml` | Configuração do servidor (o painel usa o tema padrão) |
