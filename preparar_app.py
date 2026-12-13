"""
Prepara os dados do painel Streamlit (app.py).

Refaz o pipeline do notebook malha_fiscal_iss.ipynb (indicadores, regras,
Isolation Forest, LOF, XGBoost out-of-fold, score combinado e SHAP) e grava
em app_dados/ tudo o que o painel exibe. Uso: python preparar_app.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DADOS = Path("dados")
SAIDA = Path("app_dados"); SAIDA.mkdir(exist_ok=True)
SEED = 42
N_MESES = 24

print("Lendo as bases...")
cad = pd.read_csv(DADOS / "contribuintes.csv")
nf = pd.read_csv(DADOS / "nfse.csv.gz")
tom = pd.read_csv(DADOS / "servicos_tomados.csv")
pg = pd.read_csv(DADOS / "pgdas.csv")
cart = pd.read_csv(DADOS / "cartoes_pix.csv")
arr = pd.read_csv(DADOS / "arrecadacao.csv")
rot = pd.read_csv(DADOS / "rotulos.csv").fillna({"tipologias": ""})

# ---------------------------------------------------------------------------
# Resumos para a visão geral
# ---------------------------------------------------------------------------
nf["valida"] = nf.situacao.eq("NORMAL")
nv = nf[nf.valida]
resumo = {
    "contribuintes": len(cad),
    "notas": len(nf),
    "valor_notas": float(nv.valor_servico.sum()),
    "competencias": int(nf.competencia.nunique()),
    "fraudes": int(rot.fraude.sum()),
    "prevalencia": float(rot.fraude.mean()),
    "comp_ini": str(nf.competencia.min()),
    "comp_fim": str(nf.competencia.max()),
}
pd.Series(resumo).to_csv(SAIDA / "resumo.csv", header=["valor"])

mensal = pd.DataFrame({
    "valor_nfse": nv.groupby("competencia").valor_servico.sum(),
    "qtd_notas": nf.groupby("competencia").size(),
    "cartao_pix": cart.groupby("competencia").valor_cartao_pix.sum(),
    "iss_declarado": arr.groupby("competencia").iss_declarado.sum(),
    "iss_pago": arr.groupby("competencia").iss_pago.sum(),
})
mensal.index.name = "competencia"
mensal.to_csv(SAIDA / "mensal.csv")

situacao = nf.situacao.value_counts().rename_axis("situacao").rename("notas")
situacao.to_csv(SAIDA / "situacao_notas.csv")

BENFORD = np.log10(1 + 1 / np.arange(1, 10))
def primeiro_digito(v):
    v = np.asarray(v, float); v = v[v >= 1]
    return (v / 10 ** np.floor(np.log10(v))).astype(int)

obs = np.bincount(primeiro_digito(nf.valor_servico), minlength=10)[1:]
pd.DataFrame({"digito": range(1, 10), "observado": obs / obs.sum(), "benford": BENFORD}) \
  .to_csv(SAIDA / "benford.csv", index=False)

# ---------------------------------------------------------------------------
# Indicadores por contribuinte (idêntico ao notebook)
# ---------------------------------------------------------------------------
print("Calculando indicadores...")
ids = cad.id_contribuinte
F = pd.DataFrame(index=pd.Index(ids, name="id_contribuinte"))
F["receita_nfse"] = nv.groupby("id_prestador").valor_servico.sum()
F["qtd_notas"] = nf.groupby("id_prestador").size()
F["taxa_cancelamento"] = nf.situacao.eq("CANCELADA").groupby(nf.id_prestador).mean()
F["share_outro_mun"] = nv.valor_servico.where(nv.municipio_incidencia.eq("OUTRO"), 0).groupby(nv.id_prestador).sum() / F.receita_nfse
F["ratio_deducao"] = nv.groupby("id_prestador").valor_deducoes.sum() / F.receita_nfse
F["aliq_media"] = (nv.valor_servico * nv.aliquota).groupby(nv.id_prestador).sum() / F.receita_nfse
item_cad = nv.id_prestador.map(cad.set_index("id_contribuinte").item_lc116_cadastro)
F["share_item_divergente"] = nv.valor_servico.where(nv.item_lc116.astype(str) != item_cad.astype(str), 0).groupby(nv.id_prestador).sum() / F.receita_nfse
F["share_valores_redondos"] = (nf.valor_servico % 100 == 0).groupby(nf.id_prestador).mean()

def benford_mad(v):
    d = primeiro_digito(v)
    if len(d) < 50: return np.nan
    p = np.bincount(d, minlength=10)[1:] / len(d)
    return np.abs(p - BENFORD).mean()
F["benford_mad"] = nf.groupby("id_prestador").valor_servico.apply(benford_mad)

F["cartao_pix"] = cart.groupby("id_contribuinte").valor_cartao_pix.sum()
F["pgdas_servicos"] = pg.groupby("id_contribuinte").receita_servicos.sum()
F["pgdas_comercio"] = pg.groupby("id_contribuinte").receita_comercio.sum()
F[["pgdas_servicos", "pgdas_comercio"]] = F[["pgdas_servicos", "pgdas_comercio"]].fillna(0)
F["ratio_cartao_receita"] = F.cartao_pix / (F.receita_nfse.fillna(0) + F.pgdas_comercio).clip(lower=1)

simples = cad.set_index("id_contribuinte").regime.eq("SIMPLES")
F["ratio_pgdas_nfse"] = np.where(simples, F.pgdas_servicos / F.receita_nfse.clip(lower=1), np.nan)
F["share_comercio_pgdas"] = np.where(simples, F.pgdas_comercio / (F.pgdas_servicos + F.pgdas_comercio).clip(lower=1), np.nan)

loc = nv[nv.id_tomador.str.startswith("C")].groupby(["id_prestador", "id_tomador", "competencia"]).valor_servico.sum()
cruz = tom.set_index(["id_prestador", "id_tomador", "competencia"]).valor_declarado.to_frame().join(loc, how="left").fillna(0)
cruz["sem_nota"] = (cruz.valor_declarado - cruz.valor_servico).clip(lower=0)
F["gap_tomados"] = cruz.groupby(level=0).sem_nota.sum() / F.receita_nfse.clip(lower=1)

a = arr.groupby("id_contribuinte")[["iss_declarado", "iss_pago"]].sum()
F["inadimplencia"] = 1 - a.iss_pago / a.iss_declarado.clip(lower=1)

cadi = cad.set_index("id_contribuinte")
F["log_rec_por_empregado"] = np.log1p(F.receita_nfse.fillna(0) / (N_MESES / 12) / cadi.n_empregados)

comp = sorted(nf.competencia.unique()); ini, fim = comp[:6], comp[-6:]
r_m = nv.groupby(["id_prestador", "competencia"]).valor_servico.sum().unstack(fill_value=0)
c_m = cart.pivot(index="id_contribuinte", columns="competencia", values="valor_cartao_pix")
F["var_receita"] = (r_m[fim].sum(1) + 1) / (r_m[ini].sum(1) + 1)
F["var_ratio_cartao"] = ((c_m[fim].sum(1) + 1) / (r_m.reindex(c_m.index).fillna(0)[fim].sum(1) + 1)) / \
                        ((c_m[ini].sum(1) + 1) / (r_m.reindex(c_m.index).fillna(0)[ini].sum(1) + 1))

F["cnae"] = cadi.cnae
def z_cnae(col):
    g = F.groupby("cnae")[col]
    med = g.transform("median"); mad = g.transform(lambda x: (x - x.median()).abs().median())
    return (F[col] - med) / (1.4826 * mad + 1e-6 + 0.05 * med.abs())
for col in ["ratio_cartao_receita", "taxa_cancelamento", "share_outro_mun", "ratio_deducao",
            "aliq_media", "log_rec_por_empregado", "var_ratio_cartao", "benford_mad"]:
    F["z_" + col] = z_cnae(col)
F = F.drop(columns="cnae")

y = rot.set_index("id_contribuinte").fraude.reindex(F.index)
tip = rot.set_index("id_contribuinte").tipologias.reindex(F.index)

# séries mensais por contribuinte (NFS-e válidas x cartões/PIX x PGDAS-D)
serie = pd.DataFrame({
    "nfse": nv.groupby(["id_prestador", "competencia"]).valor_servico.sum(),
}).rename_axis(["id_contribuinte", "competencia"])
serie = serie.join(cart.set_index(["id_contribuinte", "competencia"]).valor_cartao_pix.rename("cartao_pix"), how="outer")
serie = serie.join(pg.set_index(["id_contribuinte", "competencia"]).receita_servicos.rename("pgdas_servicos"), how="outer")
serie.fillna(0).reset_index().to_parquet(SAIDA / "serie_contribuinte.parquet", index=False)

# ---------------------------------------------------------------------------
# Regras de malha
# ---------------------------------------------------------------------------
print("Aplicando regras de malha...")
REGRAS = {
    "R01_cartao_maior_que_receita": (F.ratio_cartao_receita > 1.05, 3),
    "R02_pgdas_menor_que_nfse": (F.ratio_pgdas_nfse < 0.90, 3),
    "R03_tomador_sem_nota": (F.gap_tomados > 0.05, 3),
    "R04_incidencia_outro_mun": ((F.share_outro_mun > 0.20) & (F.z_share_outro_mun > 3), 2),
    "R05_deducao_atipica": (F.z_ratio_deducao > 3, 2),
    "R06_item_divergente_cnae": (F.share_item_divergente > 0.10, 2),
    "R07_cancelamento_atipico": (F.taxa_cancelamento > 0.05, 2),
    "R08_receita_por_empregado": (F.z_log_rec_por_empregado < -2.5, 1),
    "R09_declarado_nao_pago": (F.inadimplencia > 0.10, 1),
    "R10_gap_cartao_crescente": (F.var_ratio_cartao > 1.25, 1),
    "R11_benford_atipico_setor": (F.z_benford_mad > 3, 1),
}
ALERTAS = pd.DataFrame({k: v[0].fillna(False).astype(int) for k, v in REGRAS.items()})
PESOS = pd.Series({k: v[1] for k, v in REGRAS.items()})
score_regras = ALERTAS.mul(PESOS).sum(1) + 1e-3 * F.receita_nfse.fillna(0).rank(pct=True)

pd.DataFrame({
    "regra": ALERTAS.columns,
    "peso": PESOS.values,
    "alertas": ALERTAS.sum().values,
    "precisao": [y[ALERTAS[c] == 1].mean() if ALERTAS[c].sum() else np.nan for c in ALERTAS],
    "recall": [ALERTAS.loc[y == 1, c].mean() for c in ALERTAS],
}).to_csv(SAIDA / "regras.csv", index=False)

# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
FEATS = ["ratio_cartao_receita", "ratio_pgdas_nfse", "share_comercio_pgdas", "gap_tomados",
         "share_outro_mun", "ratio_deducao", "aliq_media", "share_item_divergente", "taxa_cancelamento",
         "share_valores_redondos", "benford_mad", "inadimplencia", "var_receita", "var_ratio_cartao",
         "z_ratio_cartao_receita", "z_taxa_cancelamento", "z_share_outro_mun", "z_ratio_deducao",
         "z_aliq_media", "z_log_rec_por_empregado", "z_var_ratio_cartao", "z_benford_mad"]
X = F[FEATS].replace([np.inf, -np.inf], np.nan)
X_imp = X.fillna(X.median())
X_sc = pd.DataFrame(RobustScaler().fit_transform(X_imp), index=X.index, columns=FEATS).clip(-20, 20)

print("Detecção de anomalias...")
iso = IsolationForest(n_estimators=500, random_state=SEED).fit(X_sc)
score_iso = pd.Series(-iso.score_samples(X_sc), index=F.index)
lof = LocalOutlierFactor(n_neighbors=50); lof.fit(X_sc)
score_lof = pd.Series(-lof.negative_outlier_factor_, index=F.index)

print("XGBoost com validação cruzada...")
X_ml = X.fillna(-999)
def xgb_model():
    return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=2,
                         scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                         eval_metric="aucpr", random_state=SEED, n_jobs=-1)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = pd.Series(0.0, index=F.index)
for tr, te in skf.split(X_ml, y):
    m = xgb_model().fit(X_ml.iloc[tr], y.iloc[tr])
    oof.iloc[te] = m.predict_proba(X_ml.iloc[te])[:, 1]
score_xgb = oof
score_comb = 0.3 * score_regras.rank(pct=True) + 0.2 * score_iso.rank(pct=True) + 0.5 * score_xgb.rank(pct=True)

SCORES = {"Regras de malha": score_regras, "Isolation Forest": score_iso, "LOF": score_lof,
          "XGBoost (out-of-fold)": score_xgb, "Score combinado": score_comb}

linhas, curvas, topk = [], [], []
for nome, s in SCORES.items():
    ordem = s.sort_values(ascending=False).index
    lin = {"abordagem": nome, "AUC-PR": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s)}
    for k in [50, 100, 200]:
        lin[f"precision@{k}"] = y.loc[ordem[:k]].mean()
        lin[f"recall@{k}"] = y.loc[ordem[:k]].sum() / y.sum()
    linhas.append(lin)
    p, r, _ = precision_recall_curve(y, s)
    curvas.append(pd.DataFrame({"abordagem": nome, "precisao": p, "recall": r}).iloc[::max(1, len(p) // 600)])
    acum = y.loc[ordem].cumsum().values
    k = np.arange(1, len(ordem) + 1)
    topk.append(pd.DataFrame({"abordagem": nome, "k": k, "precision": acum / k, "recall": acum / y.sum()}).iloc[:600])
metricas = pd.DataFrame(linhas).set_index("abordagem")
metricas.to_csv(SAIDA / "metricas.csv")
pd.concat(curvas).to_csv(SAIDA / "curvas_pr.csv", index=False)
pd.concat(topk).to_csv(SAIDA / "curva_topk.csv", index=False)

# recall por tipologia no top 200
tip_expl = tip.str.split("|").explode(); tip_expl = tip_expl[tip_expl != ""]
lin = {}
for nome, s in [("Regras de malha", score_regras), ("Isolation Forest", score_iso),
                ("XGBoost (out-of-fold)", score_xgb), ("Score combinado", score_comb)]:
    topo = set(s.sort_values(ascending=False).index[:200])
    lin[nome] = tip_expl.groupby(tip_expl).apply(lambda g: np.mean([i in topo for i in g.index]))
rec_tip = pd.DataFrame(lin); rec_tip["n"] = tip_expl.value_counts()
rec_tip.index.name = "tipologia"
rec_tip.to_csv(SAIDA / "recall_tipologia.csv")

# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
print("Valores SHAP...")
modelo = xgb_model().fit(X_ml, y)
expl = shap.TreeExplainer(modelo)
sv = expl(X_ml)
pd.DataFrame(sv.values, index=F.index, columns=FEATS).to_parquet(SAIDA / "shap_valores.parquet")
base = float(np.atleast_1d(sv.base_values)[0])
pd.Series({"base_value": base}).to_csv(SAIDA / "shap_base.csv", header=["valor"])

# ---------------------------------------------------------------------------
# Tabela principal por contribuinte
# ---------------------------------------------------------------------------
tabela = cad.set_index("id_contribuinte").join(F).join(ALERTAS)
tabela["score_regras"] = score_regras
tabela["score_iso"] = score_iso
tabela["score_lof"] = score_lof
tabela["score_xgb"] = score_xgb
tabela["score"] = score_comb
tabela["regras"] = [", ".join(c.split("_", 1)[0] for c in ALERTAS.columns if ALERTAS.loc[i, c]) for i in F.index]
tabela["fraude"] = y
tabela["tipologia_real"] = tip
tabela = tabela.sort_values("score", ascending=False)
tabela["posicao"] = range(1, len(tabela) + 1)
tabela.to_parquet(SAIDA / "contribuintes.parquet")

print()
print(metricas[["AUC-PR", "precision@100", "recall@200"]].round(3).to_string())
print(f"\nArquivos gravados em {SAIDA.resolve()}")
