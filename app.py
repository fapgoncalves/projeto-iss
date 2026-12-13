"""
Painel da Malha Fiscal Inteligente do ISS (Projeto Integrador, UTFPR).

Antes da primeira execução: python preparar_app.py
Para abrir o painel:       streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DADOS = Path(__file__).parent / "app_dados"
RESULTADOS = Path(__file__).parent / "resultados"

# Paleta padrão dos gráficos do Streamlit
AZUL = "#0068C9"
AZUL_CLARO = "#83C9FF"
VERMELHO = "#FF2B2B"
VERDE = "#29B09D"
ROXO = "#6D3FC0"
CINZA = "#808495"
CINZA_CLARO = "#D5DAE5"
TEXTO = "#31333F"
CORES_ABORDAGEM = {
    "Regras de malha": VERDE,
    "Isolation Forest": AZUL_CLARO,
    "LOF": ROXO,
    "XGBoost (out-of-fold)": VERMELHO,
    "Score combinado": AZUL,
}

st.set_page_config(page_title="Malha Fiscal Inteligente do ISS", page_icon="📊", layout="wide")


# ---------------------------------------------------------------------------
# Rótulos em português
# ---------------------------------------------------------------------------
NOMES_IND = {
    "ratio_cartao_receita": "Cartão/PIX ÷ receita documentada",
    "ratio_pgdas_nfse": "Receita no PGDAS-D ÷ receita nas NFS-e",
    "share_comercio_pgdas": "Parcela de comércio declarada no PGDAS-D",
    "gap_tomados": "Serviços tomados sem NFS-e ÷ receita",
    "share_outro_mun": "Parcela com ISS em outro município",
    "ratio_deducao": "Deduções ÷ receita",
    "aliq_media": "Alíquota média efetiva",
    "share_item_divergente": "Parcela com item LC 116 divergente do cadastro",
    "taxa_cancelamento": "Taxa de cancelamento de notas",
    "share_valores_redondos": "Proporção de valores redondos",
    "benford_mad": "Desvio da Lei de Benford (MAD)",
    "inadimplencia": "ISS declarado e não pago",
    "var_receita": "Variação da receita (últimos ÷ primeiros 6 meses)",
    "var_ratio_cartao": "Variação de cartão/receita (últimos ÷ primeiros 6 meses)",
    "z_ratio_cartao_receita": "Cartão/PIX ÷ receita (z no CNAE)",
    "z_taxa_cancelamento": "Taxa de cancelamento (z no CNAE)",
    "z_share_outro_mun": "ISS em outro município (z no CNAE)",
    "z_ratio_deducao": "Deduções ÷ receita (z no CNAE)",
    "z_aliq_media": "Alíquota média (z no CNAE)",
    "z_log_rec_por_empregado": "Receita por empregado (z no CNAE)",
    "z_var_ratio_cartao": "Variação de cartão/receita (z no CNAE)",
    "z_benford_mad": "Desvio de Benford (z no CNAE)",
}
FEATS = list(NOMES_IND)

REGRAS_DESC = {
    "R01": "Recebimentos por cartão/PIX acima da receita documentada (> 105%)",
    "R02": "Receita no PGDAS-D menor que a das NFS-e (< 90%)",
    "R03": "Serviços declarados por tomadores sem NFS-e (> 5% da receita)",
    "R04": "ISS recolhido em outro município acima do padrão do setor",
    "R05": "Deduções atípicas para o setor",
    "R06": "Item da LC 116 divergente do cadastro (> 10% da receita)",
    "R07": "Cancelamento de notas acima de 5%",
    "R08": "Receita por empregado muito abaixo do setor",
    "R09": "ISS declarado e não pago (> 10%)",
    "R10": "Distância entre cartão/PIX e notas crescendo no tempo",
    "R11": "Primeiro dígito dos valores fora do padrão do setor (Benford)",
}

TIPOLOGIAS = {
    "A_omissao_receita_cartao": "A · Omissão de receita recebida por cartão/PIX",
    "B_pgdas_subdeclarado": "B · PGDAS-D subdeclarado",
    "C_servico_sem_nota_pj": "C · Serviço a PJ sem nota",
    "D_local_incidencia": "D · Falso local de incidência",
    "E_deducao_inflada": "E · Dedução inflada",
    "F_fuga_aliquota": "F · Fuga de alíquota",
    "G_cancelamento": "G · Cancelamento indevido",
}

def brl(v, casas=0):
    if pd.isna(v):
        return "–"
    s = f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {s}"

def num(v, casas=0):
    s = f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s

def pct(v, casas=0):
    return "–" if pd.isna(v) else f"{v * 100:.{casas}f}%".replace(".", ",")

def estilo(fig, altura=380, legenda=True, dentro=False):
    fig.update_layout(
        height=altura, margin=dict(l=10, r=10, t=70, b=10),
        title=dict(y=0.98, yanchor="top", x=0, xanchor="left"),
        font=dict(size=13), showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        separators=",.",
    )
    if dentro:
        fig.update_layout(legend=dict(orientation="v", x=0.02, y=0.02, xanchor="left", yanchor="bottom",
                                      borderwidth=0))
    fig.update_xaxes(zeroline=False)
    fig.update_yaxes(zeroline=False)
    return fig

def faixa(selo, titulo, sub):
    st.caption(selo)
    st.title(titulo)
    st.write(sub)

# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
@st.cache_data
def carregar():
    d = {
        "tab": pd.read_parquet(APP_DADOS / "contribuintes.parquet"),
        "shap": pd.read_parquet(APP_DADOS / "shap_valores.parquet"),
        "serie": pd.read_parquet(APP_DADOS / "serie_contribuinte.parquet"),
        "resumo": pd.read_csv(APP_DADOS / "resumo.csv", index_col=0).valor,
        "mensal": pd.read_csv(APP_DADOS / "mensal.csv"),
        "benford": pd.read_csv(APP_DADOS / "benford.csv"),
        "situacao": pd.read_csv(APP_DADOS / "situacao_notas.csv"),
        "regras": pd.read_csv(APP_DADOS / "regras.csv"),
        "metricas": pd.read_csv(APP_DADOS / "metricas.csv", index_col=0),
        "curvas": pd.read_csv(APP_DADOS / "curvas_pr.csv"),
        "topk": pd.read_csv(APP_DADOS / "curva_topk.csv"),
        "rec_tip": pd.read_csv(APP_DADOS / "recall_tipologia.csv", index_col=0),
        "base": float(pd.read_csv(APP_DADOS / "shap_base.csv", index_col=0).valor.iloc[0]),
    }
    rob = RESULTADOS / "robustez_tipologia_nao_vista.csv"
    d["robustez"] = pd.read_csv(rob, index_col=0) if rob.exists() else None
    return d

if not (APP_DADOS / "contribuintes.parquet").exists():
    st.error("Os dados do painel ainda não foram gerados. Rode `python preparar_app.py` na pasta do projeto e recarregue a página.")
    st.stop()

D = carregar()
TAB = D["tab"]
N = len(TAB)

# ---------------------------------------------------------------------------
# Navegação
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Malha Fiscal ISS")
    st.caption("UTFPR · Ciência de Dados")
    st.write("")
    pagina = st.radio("Navegação", ["Visão geral", "Indicadores de risco", "Desempenho dos modelos",
                                    "Ranking da malha", "Explicação por contribuinte"],
                      label_visibility="collapsed")
    st.write("")
    st.caption("Base sintética de um município hipotético. Todos os dados são fictícios.")
    st.caption("Projeto Integrador · Fabricio Aparecido Gonçalves")

# ===========================================================================
# 1. Visão geral
# ===========================================================================
if pagina == "Visão geral":
    R = D["resumo"]
    faixa("VISÃO GERAL", "Malha Fiscal Inteligente do ISS",
          "Detecção de indícios de sonegação com regras de malha e aprendizado de máquina")

    c = st.columns(5)
    c[0].metric("Contribuintes", num(float(R.contribuintes)))
    c[1].metric("NFS-e emitidas", num(float(R.notas)))
    c[2].metric("Valor em NFS-e válidas", f"R$ {float(R.valor_notas) / 1e9:.2f} bi".replace(".", ","))
    c[3].metric("Competências", f"{int(float(R.competencias))} meses", f"{R.comp_ini} a {R.comp_fim}", delta_color="off")
    c[4].metric("Fraudes injetadas", num(float(R.fraudes)), pct(float(R.prevalencia), 1) + " da base", delta_color="off")

    m = D["mensal"]
    fig = go.Figure()
    fig.add_bar(x=m.competencia, y=m.valor_nfse / 1e6, name="NFS-e válidas", marker_color=AZUL)
    fig.add_scatter(x=m.competencia, y=m.cartao_pix / 1e6, name="Recebimentos por cartão/PIX",
                    mode="lines+markers", line=dict(color=VERMELHO, width=3))
    fig.update_layout(title="Valor mensal no município (R$ milhões)")
    st.plotly_chart(estilo(fig, 360), width="stretch")

    col1, col2 = st.columns([3, 2])
    with col1:
        rec = TAB.assign(receita_anual=TAB.receita_nfse / 2).dropna(subset=["receita_anual"])
        rec = rec[rec.receita_anual > 0]
        ordem = rec.groupby("descricao_cnae").receita_anual.median().sort_values().index
        fig = go.Figure()
        for s in ordem:
            fig.add_box(x=rec.loc[rec.descricao_cnae == s, "receita_anual"], name=s, marker_color=AZUL,
                        fillcolor="rgba(131,201,255,0.6)", line=dict(color=AZUL, width=1), boxpoints=False)
        fig.update_xaxes(type="log", title="Receita anual documentada em NFS-e (R$, escala log)")
        fig.update_layout(title="Receita por atividade")
        st.plotly_chart(estilo(fig, 520, legenda=False), width="stretch")
    with col2:
        reg = TAB.regime.value_counts()
        fig = go.Figure(go.Bar(x=reg.values, y=reg.index, orientation="h", marker_color=[AZUL, AZUL_CLARO][:len(reg)],
                               text=[num(v) for v in reg.values], textposition="outside"))
        fig.update_layout(title="Contribuintes por regime")
        st.plotly_chart(estilo(fig, 200, legenda=False), width="stretch")

        b = D["benford"]
        fig = go.Figure()
        fig.add_bar(x=b.digito, y=b.observado, name="Observado", marker_color=AZUL)
        fig.add_scatter(x=b.digito, y=b.benford, name="Lei de Benford", mode="lines+markers",
                        line=dict(color=VERMELHO, width=3))
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(dtick=1, title="Primeiro dígito do valor da nota")
        fig.update_layout(title="Primeiro dígito em todas as NFS-e")
        st.plotly_chart(estilo(fig, 300), width="stretch")

    st.subheader("Fraudes injetadas por tipologia")
    t = TAB.tipologia_real.fillna("").str.split("|").explode()
    t = t[t != ""].map(TIPOLOGIAS).value_counts().sort_values()
    fig = go.Figure(go.Bar(x=t.values, y=t.index, orientation="h", marker_color=VERMELHO,
                           text=t.values, textposition="outside"))
    st.plotly_chart(estilo(fig, 300, legenda=False), width="stretch")
    st.caption('Um contribuinte pode ter mais de uma tipologia. A base também tem comportamentos '
                'legítimos que geram falsos positivos: atividade mista, obras em outros municípios, quedas reais '
                'de faturamento, inadimplência e defasagem entre cartão e nota.')

# ===========================================================================
# 2. Indicadores de risco
# ===========================================================================
elif pagina == "Indicadores de risco":
    faixa("INDICADORES DE RISCO", "22 indicadores e 11 regras de malha",
          "Cruzamentos entre NFS-e, cartões/PIX, PGDAS-D, serviços tomados, arrecadação e cadastro")

    col1, col2 = st.columns([1, 2])
    with col1:
        ind = st.selectbox("Indicador", FEATS, format_func=lambda c: NOMES_IND[c])
        st.caption('Os indicadores marcados com “z no CNAE” comparam o contribuinte com o seu '
                    'próprio setor (mediana e desvio absoluto mediano), para que atividades diferentes possam '
                    'ser comparadas.')
        v = TAB[[ind, "fraude"]].replace([np.inf, -np.inf], np.nan).dropna()
        med = v.groupby("fraude")[ind].median()
        st.metric("Mediana entre os regulares", num(med.get(0, np.nan), 3))
        st.metric("Mediana entre os fraudadores", num(med.get(1, np.nan), 3))
    with col2:
        lo, hi = v[ind].quantile([0.01, 0.99])
        fig = go.Figure()
        for lab, nome, cor in [(0, "Regulares", CINZA_CLARO), (1, "Fraudadores", VERMELHO)]:
            x = v.loc[v.fraude == lab, ind].clip(lo, hi)
            fig.add_histogram(x=x, name=nome, histnorm="probability density", marker_color=cor,
                              opacity=0.75, nbinsx=45)
        fig.update_layout(barmode="overlay", title=f"Distribuição: {NOMES_IND[ind]}")
        st.plotly_chart(estilo(fig, 420), width="stretch")

    st.subheader("Regras de malha")
    r = D["regras"].copy()
    r["codigo"] = r.regra.str.split("_").str[0]
    r["Regra"] = r.codigo + " · " + r.codigo.map(REGRAS_DESC)
    tabela = r[["Regra", "peso", "alertas", "precisao", "recall"]].rename(
        columns={"peso": "Peso", "alertas": "Alertas", "precisao": "Precisão", "recall": "Recall"})
    st.dataframe(tabela, hide_index=True, width="stretch",
                 column_config={
                     "Precisão": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                     "Recall": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                 })
    st.caption('Os limiares foram definidos “como faria a fiscalização”, sem olhar os rótulos. '
                'O score de regras é a soma ponderada dos alertas. Precisão e recall usam os rótulos apenas para avaliação.')

    st.subheader("Quantas regras cada contribuinte dispara")
    qtd = TAB.regras.fillna("").apply(lambda s: 0 if s == "" else len(s.split(", ")))
    g = pd.DataFrame({"qtd": qtd, "fraude": TAB.fraude}).groupby("qtd").agg(total=("fraude", "size"), fraudes=("fraude", "sum"))
    fig = go.Figure()
    fig.add_bar(x=g.index, y=g.total - g.fraudes, name="Regulares", marker_color=CINZA_CLARO)
    fig.add_bar(x=g.index, y=g.fraudes, name="Fraudadores", marker_color=VERMELHO)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(dtick=1, title="Número de regras disparadas")
    fig.update_yaxes(type="log", title="Contribuintes (escala log)")
    st.plotly_chart(estilo(fig, 340), width="stretch")

# ===========================================================================
# 3. Desempenho dos modelos
# ===========================================================================
elif pagina == "Desempenho dos modelos":
    faixa("DESEMPENHO DOS MODELOS", "Regras, anomalias e XGBoost",
          "Avaliação com validação cruzada em 5 dobras: cada contribuinte é pontuado por um modelo que não o viu no treino")

    met = D["metricas"]
    k = st.radio("Capacidade da equipe (contribuintes analisados)", [50, 100, 200], index=1, horizontal=True)
    prev = TAB.fraude.mean()
    c = st.columns(len(met) + 1)
    c[0].metric("Seleção aleatória", pct(prev), "linha de base", delta_color="off")
    for col, (nome, lin) in zip(c[1:], met.iterrows()):
        col.metric(nome.replace(" (out-of-fold)", ""), pct(lin[f"precision@{k}"]),
                   f"recall {pct(lin[f'recall@{k}'])}", delta_color="off")
    st.caption(f'Precisão entre os {k} contribuintes de maior risco ({pct(k / N, 1)} da base). '
                'Abaixo de cada valor, o recall: a fração de todos os fraudadores que entrou na lista.')

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        for nome, g in D["curvas"].groupby("abordagem", sort=False):
            ap = met.loc[nome, "AUC-PR"]
            fig.add_scatter(x=g.recall, y=g.precisao, mode="lines", line_shape="hv",
                            name=f"{nome.replace(' (out-of-fold)', '')} (AP {ap:.2f})".replace(".", ","),
                            line=dict(color=CORES_ABORDAGEM[nome], width=3 if "XGB" in nome else 2))
        fig.add_hline(y=prev, line_dash="dash", line_color=CINZA, annotation_text="aleatório")
        fig.update_xaxes(title="Recall", range=[0, 1.01], tickformat=".0%")
        fig.update_yaxes(title="Precisão", range=[0, 1.03], tickformat=".0%")
        fig.update_layout(title="Curvas precisão-revocação")
        st.plotly_chart(estilo(fig, 460, dentro=True), width="stretch")
    with col2:
        fig = go.Figure()
        for nome, g in D["topk"].groupby("abordagem", sort=False):
            fig.add_scatter(x=g.k, y=g.precision, mode="lines", name=nome.replace(" (out-of-fold)", ""),
                            line=dict(color=CORES_ABORDAGEM[nome], width=3 if "XGB" in nome else 2))
        fig.add_vline(x=k, line_dash="dot", line_color=CINZA)
        fig.update_xaxes(title="Tamanho da lista de malha (k)")
        fig.update_yaxes(title="Precisão nos k primeiros", range=[0, 1.03], tickformat=".0%")
        fig.update_layout(title="Precisão conforme o tamanho da lista")
        st.plotly_chart(estilo(fig, 460, dentro=True), width="stretch")

    st.subheader("Tabela de métricas")
    mostra = met.copy()
    mostra.index = [i.replace(" (out-of-fold)", "") for i in mostra.index]
    st.dataframe(mostra.style.format("{:.3f}", decimal=","), width="stretch")

    st.subheader("Recall por tipologia de fraude (top 200)")
    rt = D["rec_tip"].copy()
    rt.index = [TIPOLOGIAS.get(i, i) for i in rt.index]
    cols = [c for c in rt.columns if c != "n"]
    fig = go.Figure(go.Heatmap(
        z=rt[cols].values, x=[c.replace(" (out-of-fold)", "") for c in cols], y=[f"{i} (n={n})" for i, n in zip(rt.index, rt.n)],
        colorscale="Blues", zmin=0, zmax=1,
        text=[[pct(v) for v in row] for row in rt[cols].values], texttemplate="%{text}",
        showscale=False))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(estilo(fig, 380, legenda=False), width="stretch")

    if D["robustez"] is not None:
        st.subheader("Robustez: tipologia não vista no treino")
        rb = D["robustez"].copy()
        rb.index = [TIPOLOGIAS.get(i, i) for i in rb.index]
        fig = go.Figure()
        fig.add_bar(y=rb.index, x=rb["XGB visto"], name="XGBoost (tipologia vista)", orientation="h", marker_color=CINZA_CLARO)
        fig.add_bar(y=rb.index, x=rb["XGB não visto"], name="XGBoost (tipologia não vista)", orientation="h", marker_color=AZUL)
        fig.add_bar(y=rb.index, x=rb["Combinado não visto"], name="Combinado (não vista)", orientation="h", marker_color=VERMELHO)
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickformat=".0%", range=[0, 1.05], title="Recall no top 200")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(estilo(fig, 460), width="stretch")
        st.caption('Para cada tipologia, o XGBoost foi retreinado sem nenhum fraudador daquele tipo, '
                    'simulando um esquema novo. O score combinado, que mantém regras e anomalias, recupera parte da perda.')

# ===========================================================================
# 4. Ranking da malha
# ===========================================================================
elif pagina == "Ranking da malha":
    faixa("RANKING DA MALHA", "Contribuintes priorizados para fiscalização",
          "Ordenados pelo score combinado (30% regras, 20% Isolation Forest, 50% XGBoost)")

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2, 1, 2, 1])
        cnaes = f1.multiselect("Atividade (CNAE)", sorted(TAB.descricao_cnae.unique()), placeholder="Todas")
        regimes = f2.multiselect("Regime", sorted(TAB.regime.unique()), placeholder="Todos")
        regras_sel = f3.multiselect("Disparou a regra", list(REGRAS_DESC), placeholder="Qualquer",
                                    format_func=lambda c: f"{c} · {REGRAS_DESC[c][:38]}…")
        top_n = f4.number_input("Mostrar os primeiros", 10, N, 200, step=10)
        g1, g2, g3 = st.columns([2, 2, 1])
        smin = g1.slider("Score combinado mínimo", 0.0, 1.0, 0.0, 0.01)
        receita_max = float(np.nanmax(TAB.receita_nfse))
        rmin = g2.number_input("Receita mínima em NFS-e (R$, 24 meses)", 0.0, receita_max, 0.0, step=10000.0)
        aval = g3.toggle("Mostrar rótulo real", help="Mostra a tipologia injetada. Use só para avaliar o modelo.")

    df = TAB.copy()
    if cnaes: df = df[df.descricao_cnae.isin(cnaes)]
    if regimes: df = df[df.regime.isin(regimes)]
    for rg in regras_sel: df = df[df.regras.fillna("").str.contains(rg)]
    df = df[(df.score >= smin) & (df.receita_nfse.fillna(0) >= rmin)].head(int(top_n))

    c = st.columns(4)
    c[0].metric("Contribuintes na lista", num(len(df)))
    c[1].metric("Receita em NFS-e somada", f"R$ {df.receita_nfse.sum() / 1e6:.1f} mi".replace(".", ","))
    c[2].metric("Score médio", num(df.score.mean(), 3) if len(df) else "–")
    if aval:
        c[3].metric("Fraudadores na lista (avaliação)", f"{int(df.fraude.sum())} de {len(df)}",
                    pct(df.fraude.mean()) if len(df) else None, delta_color="off")

    vis = df.reset_index()[["posicao", "id_contribuinte", "razao_social", "descricao_cnae", "regime",
                            "receita_nfse", "score", "score_xgb", "regras"]]
    vis.columns = ["Posição", "Contribuinte", "Razão social", "Atividade", "Regime", "Receita NFS-e (R$)",
                   "Score combinado", "Prob. XGBoost", "Regras disparadas"]
    if aval:
        vis["Tipologia real"] = df.tipologia_real.fillna("").replace("", "-").values
    st.dataframe(vis, hide_index=True, width="stretch", height=560,
                 column_config={
                     "Receita NFS-e (R$)": st.column_config.NumberColumn(format="localized"),
                     "Score combinado": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                     "Prob. XGBoost": st.column_config.NumberColumn(format="%.3f"),
                 })
    st.download_button("Baixar a lista em CSV", vis.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "lista_malha.csv", "text/csv")
    st.caption('Para ver por que um contribuinte está na lista, abra “Explicação por contribuinte” '
                'e escolha o código dele.')

# ===========================================================================
# 5. Explicação por contribuinte
# ===========================================================================
else:
    faixa("EXPLICAÇÃO POR CONTRIBUINTE", "Por que este contribuinte está na malha",
          "Valores SHAP do XGBoost: quanto cada indicador empurrou o risco para cima ou para baixo")

    opcoes = TAB.index.tolist()
    rot = {i: f"{p}º · {i} · {d}" for i, p, d in zip(TAB.index, TAB.posicao, TAB.descricao_cnae)}
    cid = st.selectbox("Contribuinte (ordenado pelo ranking)", opcoes, format_func=lambda i: rot[i])
    lin = TAB.loc[cid]

    c = st.columns(4)
    c[0].metric("Posição no ranking", f"{int(lin.posicao)}º", f"de {num(N)}", delta_color="off")
    c[1].metric("Score combinado", num(lin.score, 3))
    c[2].metric("Probabilidade XGBoost", pct(lin.score_xgb, 1))
    c[3].metric("Receita NFS-e (24 meses)", "–" if pd.isna(lin.receita_nfse) else f"R$ {num(lin.receita_nfse / 1e3)} mil")
    st.markdown(f"**{lin.razao_social}** · {lin.regime} · {lin.descricao_cnae} (CNAE {lin.cnae}) · item LC 116 cadastrado "
                f"{lin.item_lc116_cadastro} · {int(lin.n_empregados)} empregado(s)")

    disparadas = [r for r in str(lin.regras or "").split(", ") if r]
    if disparadas:
        st.markdown("**Regras de malha disparadas:** " + " ".join(f":red-badge[{r}]" for r in disparadas))
        for r in disparadas:
            st.markdown(f"- **{r}**: {REGRAS_DESC[r]}")
    else:
        st.markdown("**Nenhuma regra de malha disparada.** O risco vem dos modelos.")

    col1, col2 = st.columns([1, 1])
    with col1:
        sv = D["shap"].loc[cid]
        n_mostra = 10
        ordem = sv.abs().sort_values(ascending=False).index
        top = sv[ordem[:n_mostra]]
        resto = sv[ordem[n_mostra:]].sum()
        nomes = [NOMES_IND[f] for f in top.index]
        valores = list(top.values)
        if len(ordem) > n_mostra:
            nomes.append(f"Outros {len(ordem) - n_mostra} indicadores"); valores.append(resto)
        nomes, valores = nomes[::-1], valores[::-1]
        fig = go.Figure(go.Waterfall(
            orientation="h", y=nomes, x=valores, base=D["base"],
            increasing=dict(marker=dict(color=VERMELHO)),
            decreasing=dict(marker=dict(color=AZUL)),
            text=[f"{v:+.2f}".replace(".", ",") for v in valores], textposition="outside",
            connector=dict(line=dict(color=CINZA, width=1)), cliponaxis=False))
        fx = D["base"] + sv.sum()
        fig.update_layout(title=f"Contribuição de cada indicador (log-odds) · base {D['base']:.2f} → f(x) {fx:.2f}".replace(".", ","))
        lo = min(D["base"], D["base"] + np.cumsum(valores).min())
        hi = max(D["base"], D["base"] + np.cumsum(valores).max())
        folga = (hi - lo) * 0.15 + 0.5
        fig.update_xaxes(title="Log-odds de fraude", range=[lo - folga, hi + folga])
        st.plotly_chart(estilo(fig, 520, legenda=False), width="stretch")
        st.caption('Barras vermelhas aumentam o risco; azuis reduzem. Os valores SHAP vêm de um '
                    'XGBoost treinado com toda a base, como no notebook.')
    with col2:
        st.markdown("**Indicadores frente ao setor**")
        setor = TAB[TAB.descricao_cnae == lin.descricao_cnae]
        linhas = []
        for f in ordem[:8]:
            linhas.append({"Indicador": NOMES_IND[f],
                           "Contribuinte": TAB.loc[cid, f],
                           "Mediana do setor": setor[f].replace([np.inf, -np.inf], np.nan).median(),
                           "SHAP": sv[f]})
        st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch",
                     column_config={"Indicador": st.column_config.TextColumn(width="medium"),
                                    **{c: st.column_config.NumberColumn(format="%.3f", width="small")
                                       for c in ["Contribuinte", "Mediana do setor", "SHAP"]}})

    s = D["serie"]; s = s[s.id_contribuinte == cid].sort_values("competencia")
    if len(s):
        fig = go.Figure()
        fig.add_bar(x=s.competencia, y=s.nfse, name="NFS-e válidas", marker_color=AZUL)
        fig.add_scatter(x=s.competencia, y=s.cartao_pix, name="Cartão/PIX", mode="lines+markers",
                        line=dict(color=VERMELHO, width=3))
        if lin.regime == "SIMPLES":
            fig.add_scatter(x=s.competencia, y=s.pgdas_servicos, name="Serviços no PGDAS-D", mode="lines",
                            line=dict(color=VERDE, width=2, dash="dash"))
        fig.update_layout(title="Movimento mensal do contribuinte (R$)")
        st.plotly_chart(estilo(fig, 340), width="stretch")

    with st.expander("Avaliação: rótulo real deste contribuinte"):
        t = lin.tipologia_real or ""
        if t:
            st.write("Fraude injetada: " + "; ".join(TIPOLOGIAS.get(x, x) for x in t.split("|")))
        else:
            st.write("Contribuinte regular (sem fraude injetada).")
