"""
Gerador de base sintética para o projeto "Malha Fiscal Inteligente do ISS".

Simula um município hipotético com prestadores de serviços, suas NFS-e,
declarações de serviços tomados, PGDAS-D, recebimentos por cartão/PIX,
arrecadação e cadastro. Uma fração dos contribuintes recebe fraudes
injetadas (com rótulo e tipologia conhecidos), a partir de um mês aleatório.

Todos os dados são fictícios. Uso: python gerar_base.py [pasta_saida] [semente]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SAIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dados")
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
N_CONTRIB = 4000
MESES = pd.period_range("2024-01", "2025-12", freq="M")
T = len(MESES)
PREV_FRAUDE = 0.05

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Parâmetros setoriais (valores ilustrativos, calibráveis pela experiência fiscal)
# ---------------------------------------------------------------------------
SETORES = pd.DataFrame([
    # cnae, descricao, item LC116, aliquota, ticket, notas/mes, frac B2C, frac eletronico, deducao, prob outro mun, frac comercio, rec/empregado/ano, peso, amp. sazonal, pico
    ("8630-5/04", "Atividade odontológica",                 "4.12", 0.03,   350, 18, 0.90, 0.80, 0.00, 0.00, 0.00, 150e3, 10, 0.10, 3),
    ("8630-5/03", "Atividade médica ambulatorial",          "4.01", 0.03,   400, 20, 0.70, 0.75, 0.00, 0.00, 0.00, 180e3, 10, 0.05, 6),
    ("9602-5/01", "Cabeleireiros, manicure e pedicure",     "6.01", 0.03,    90, 40, 1.00, 0.85, 0.00, 0.00, 0.10,  60e3, 12, 0.15, 12),
    ("9313-1/00", "Academias de condicionamento físico",    "6.04", 0.03,   130, 35, 1.00, 0.90, 0.00, 0.00, 0.05,  80e3,  6, 0.20, 2),
    ("8599-6/04", "Treinamento profissional e gerencial",   "8.02", 0.02,  1500,  5, 0.30, 0.60, 0.00, 0.05, 0.00, 200e3,  5, 0.15, 4),
    ("6201-5/01", "Desenvolvimento de software sob encomenda","1.01",0.02, 8000,  3, 0.05, 0.90, 0.00, 0.10, 0.00, 250e3,  6, 0.05, 11),
    ("6920-6/01", "Atividades de contabilidade",            "17.19",0.02,   900, 12, 0.10, 0.70, 0.00, 0.00, 0.00, 120e3,  8, 0.05, 4),
    ("6911-7/01", "Serviços advocatícios",                  "17.14",0.03,  2500,  4, 0.40, 0.70, 0.00, 0.05, 0.00, 220e3,  7, 0.05, 6),
    ("4120-4/00", "Construção de edifícios",                "7.02", 0.03, 45000,  1, 0.10, 0.50, 0.35, 0.30, 0.00, 300e3,  6, 0.10, 9),
    ("4321-5/00", "Instalação e manutenção elétrica",       "7.02", 0.03,  2500,  5, 0.40, 0.60, 0.20, 0.15, 0.10, 150e3,  6, 0.05, 10),
    ("4520-0/01", "Manutenção mecânica de veículos",        "14.01",0.03,   700, 20, 0.80, 0.85, 0.00, 0.00, 0.40, 120e3,  8, 0.05, 12),
    ("8211-3/00", "Serviços combinados de escritório",      "17.02",0.03,  1200,  6, 0.10, 0.60, 0.00, 0.05, 0.00, 100e3,  4, 0.05, 6),
    ("7319-0/02", "Promoção de vendas",                     "17.06",0.03,  5000,  3, 0.05, 0.80, 0.00, 0.10, 0.00, 200e3,  4, 0.20, 11),
    ("8121-4/00", "Limpeza em prédios e domicílios",        "7.10", 0.03,  6000,  3, 0.05, 0.80, 0.00, 0.10, 0.00,  60e3,  5, 0.05, 6),
    ("7911-2/00", "Agências de viagens",                    "9.02", 0.03,  2000,  8, 0.80, 0.85, 0.00, 0.00, 0.00, 250e3,  4, 0.30, 12),
    ("8513-9/00", "Ensino fundamental",                     "8.01", 0.02,   900, 30, 1.00, 0.70, 0.00, 0.00, 0.05, 100e3,  4, 0.25, 2),
], columns=["cnae", "descricao_cnae", "item_lc116", "aliquota", "ticket", "notas_mes",
            "frac_b2c", "frac_eletronico", "deducao", "prob_outro_mun", "frac_comercio",
            "rec_por_empregado", "peso", "amp_sazonal", "mes_pico"])

# itens de alíquota reduzida usados na "fuga de alíquota"
ITENS_BAIXA = ["1.01", "8.02", "17.19"]
ITENS_RETENCAO = {"7.02", "7.10", "17.06", "17.02"}

# ---------------------------------------------------------------------------
# 1. Cadastro
# ---------------------------------------------------------------------------
ids = np.array([f"C{i:05d}" for i in range(1, N_CONTRIB + 1)])
setor_idx = rng.choice(len(SETORES), size=N_CONTRIB, p=SETORES.peso / SETORES.peso.sum())
S = SETORES.iloc[setor_idx].reset_index(drop=True)

porte_fator = rng.lognormal(0, 0.8, N_CONTRIB)
ticket_i = S.ticket.values * rng.lognormal(0, 0.3, N_CONTRIB)
lambda_i = S.notas_mes.values * porte_fator
frac_elet_i = np.clip(S.frac_eletronico.values + rng.normal(0, 0.07, N_CONTRIB), 0.2, 0.98)
# atividade mista honesta (venda de mercadorias), além da do setor
comercio_i = S.frac_comercio.values * rng.uniform(0.5, 1.5, N_CONTRIB)
mistas = rng.random(N_CONTRIB) < 0.05
comercio_i[mistas] += rng.uniform(0.2, 0.6, mistas.sum())
tendencia_i = rng.normal(0.004, 0.012, N_CONTRIB)
inadimplente_i = rng.random(N_CONTRIB) < 0.04
choque_i = np.where(rng.random(N_CONTRIB) < 0.04, rng.integers(6, T, N_CONTRIB), -1)  # queda legítima
# regime tributário pela receita anual esperada (limite do Simples: R$ 4,8 mi)
rec_anual_esp = lambda_i * ticket_i * 12 * (1 + comercio_i) * np.exp(0.55**2 / 2)
regime = np.where(rec_anual_esp > 4.8e6, "NORMAL", np.where(rng.random(N_CONTRIB) < 0.88, "SIMPLES", "NORMAL"))

# ---------------------------------------------------------------------------
# 2. Sorteio dos fraudadores e tipologias
# ---------------------------------------------------------------------------
TIPOLOGIAS = {
    "A_omissao_receita_cartao": lambda s: s.frac_b2c >= 0.3,
    "B_pgdas_subdeclarado":     None,                      # só para optantes do Simples
    "C_servico_sem_nota_pj":    lambda s: s.frac_b2c <= 0.5,
    "D_local_incidencia":       lambda s: s.prob_outro_mun <= 0.15,
    "E_deducao_inflada":        lambda s: s.deducao > 0,
    "F_fuga_aliquota":          lambda s: s.aliquota > 0.02,
    "G_cancelamento":           lambda s: True,
}
fraude = rng.random(N_CONTRIB) < PREV_FRAUDE
tipos = [[] for _ in range(N_CONTRIB)]
intens = np.zeros(N_CONTRIB)
inicio = np.full(N_CONTRIB, T)
round_vals = np.zeros(N_CONTRIB, bool)
for i in np.where(fraude)[0]:
    elegiveis = [t for t, f in TIPOLOGIAS.items()
                 if (regime[i] == "SIMPLES" if f is None else f(S.iloc[i]))]
    k = 1 if rng.random() < 0.75 else 2
    tipos[i] = list(rng.choice(elegiveis, size=min(k, len(elegiveis)), replace=False))
    # intensidade: maioria moderada, parte sutil
    intens[i] = rng.choice([rng.uniform(0.10, 0.25), rng.uniform(0.25, 0.70)], p=[0.35, 0.65])
    inicio[i] = rng.integers(0, 13)
    round_vals[i] = rng.random() < 0.4

def tem(i_arr, t):
    return np.array([t in tipos[i] for i in i_arr])

# ---------------------------------------------------------------------------
# 3. Serviços efetivamente prestados (verdade) por contribuinte x mês
# ---------------------------------------------------------------------------
m = np.arange(T)
mes_cal = np.array([p.month for p in MESES])
saz = 1 + S.amp_sazonal.values[:, None] * np.cos(2 * np.pi * (mes_cal[None, :] - S.mes_pico.values[:, None]) / 12)
trend = np.exp(tendencia_i[:, None] * m[None, :])
choque = np.where((choque_i[:, None] >= 0) & (m[None, :] >= choque_i[:, None]), 0.5, 1.0)
lam = lambda_i[:, None] * saz * trend * choque
n_notas = rng.poisson(np.maximum(lam, 0.05))

ci, ti = np.nonzero(n_notas)
reps = n_notas[ci, ti]
c = np.repeat(ci, reps)
t = np.repeat(ti, reps)
N = len(c)
print(f"Serviços gerados: {N:,}")

valor = ticket_i[c] * rng.lognormal(0, 0.55, N)
b2c = rng.random(N) < S.frac_b2c.values[c]
em_fraude = fraude[c] & (t >= inicio[c])
ri = round_vals[c] & em_fraude
valor[ri] = np.maximum(np.round(valor[ri] / 100) * 100, 100)
valor = np.round(valor, 2)

# tomador
tomador = np.where(b2c, "PF", "EXTERNO").astype(object)
pj_local = (~b2c) & (rng.random(N) < 0.5)
tomador[pj_local] = ids[rng.integers(0, N_CONTRIB, pj_local.sum())]

item = S.item_lc116.values[c].astype(object)
aliq = S.aliquota.values[c].copy()
deducao = np.round(valor * np.clip(S.deducao.values[c] + rng.normal(0, 0.04, N), 0, 0.9) * (S.deducao.values[c] > 0), 2)
outro_mun = rng.random(N) < S.prob_outro_mun.values[c]
cancel = rng.random(N) < 0.012
emitida = np.ones(N, bool)

I = intens[c]
# A: omite NFS-e de parte da receita B2C (recebida por cartão/PIX)
f = em_fraude & tem(c, "A_omissao_receita_cartao") & b2c
emitida[f & (rng.random(N) < np.clip(I * 1.2, 0, 0.9))] = False
# C: não emite nota para parte dos serviços a PJ locais
f = em_fraude & tem(c, "C_servico_sem_nota_pj") & pj_local
emitida[f & (rng.random(N) < np.clip(I * 1.3, 0, 0.95))] = False
# D: declara incidência em outro município indevidamente
f = em_fraude & tem(c, "D_local_incidencia")
outro_mun[f & (rng.random(N) < np.clip(I * 1.4, 0, 0.95))] = True
# E: infla deduções da base de cálculo
f = em_fraude & tem(c, "E_deducao_inflada")
deducao[f] = np.round(valor[f] * np.clip(S.deducao.values[c][f] + I[f] * 0.8, 0, 0.92), 2)
# F: usa item de serviço de alíquota menor
f = em_fraude & tem(c, "F_fuga_aliquota") & (rng.random(N) < np.clip(I * 1.4, 0, 0.95))
item[f] = rng.choice(ITENS_BAIXA, f.sum())
aliq[f] = 0.02
# G: cancela notas após a prestação (receita continua no cartão)
f = em_fraude & tem(c, "G_cancelamento")
cancel[f & (rng.random(N) < np.clip(I * 0.8, 0, 0.6))] = True

retido = pj_local & np.isin(item.astype(str), list(ITENS_RETENCAO))

# ---------------------------------------------------------------------------
# 4. Tabela de NFS-e (apenas notas emitidas)
# ---------------------------------------------------------------------------
dia = rng.integers(1, 29, N)
nf = pd.DataFrame({
    "id_prestador": ids[c], "competencia": MESES[t].astype(str),
    "data_emissao": [f"{MESES[k]}-{d:02d}" for k, d in zip(t, dia)],
    "id_tomador": tomador, "item_lc116": item, "valor_servico": valor,
    "valor_deducoes": deducao, "aliquota": aliq, "iss_retido": retido,
    "municipio_incidencia": np.where(outro_mun, "OUTRO", "LOCAL"),
    "situacao": np.where(cancel, "CANCELADA", "NORMAL"),
})[emitida].reset_index(drop=True)
nf.insert(0, "id_nota", np.arange(1, len(nf) + 1))
valida = nf.situacao.eq("NORMAL")
nf["valor_iss"] = np.round(np.where(nf.municipio_incidencia.eq("LOCAL") & valida,
                           (nf.valor_servico - nf.valor_deducoes) * nf.aliquota, 0), 2)

# ---------------------------------------------------------------------------
# 5. Agregados mensais "verdadeiros" e documentados
# ---------------------------------------------------------------------------
real = pd.DataFrame({"c": c, "t": t, "v": valor, "b2c": b2c})
g = real.groupby(["c", "t"])
real_tot = g.v.sum().unstack(fill_value=0).reindex(index=range(N_CONTRIB), columns=range(T), fill_value=0).values
real_b2c = real[real.b2c].groupby(["c", "t"]).v.sum().unstack(fill_value=0).reindex(index=range(N_CONTRIB), columns=range(T), fill_value=0).values
real_b2b = real_tot - real_b2c
comercio = real_tot * comercio_i[:, None]


nfv = nf[valida].copy()
nfv["c"] = nfv.id_prestador.str[1:].astype(int) - 1
nfv["t"] = pd.PeriodIndex(nfv.competencia, freq="M").map(lambda p: MESES.get_loc(p))
doc_tot = nfv.groupby(["c", "t"]).valor_servico.sum().unstack(fill_value=0).reindex(index=range(N_CONTRIB), columns=range(T), fill_value=0).values
iss_doc = nfv[~nfv.iss_retido].groupby(["c", "t"]).valor_iss.sum().unstack(fill_value=0).reindex(index=range(N_CONTRIB), columns=range(T), fill_value=0).values

# cartões / PIX (DIMP): reflete a receita real, com ruído e defasagem
eletronico = (real_b2c * frac_elet_i[:, None] + real_b2b * 0.20 + comercio * frac_elet_i[:, None])
eletronico = eletronico * rng.lognormal(0, 0.08, eletronico.shape)
desloc = rng.uniform(0, 0.12, eletronico.shape)
eletronico = eletronico * (1 - desloc) + np.roll(eletronico * desloc, 1, axis=1) * (m[None, :] > 0)

# PGDAS-D (apenas Simples)
pg_serv = doc_tot * rng.normal(1.0, 0.03, doc_tot.shape)
pg_com = comercio.copy()
idxB = np.array([("B_pgdas_subdeclarado" in tipos[i]) for i in range(N_CONTRIB)])
mesesB = idxB[:, None] & (m[None, :] >= inicio[:, None])
u = np.clip(intens * 1.1, 0, 0.8)[:, None]
reclass = (rng.random(N_CONTRIB) < 0.5)[:, None]
pg_com = np.where(mesesB & reclass, pg_com + pg_serv * u, pg_com)
pg_serv = np.where(mesesB, pg_serv * (1 - u), pg_serv)

# ---------------------------------------------------------------------------
# 6. Montagem das tabelas finais
# ---------------------------------------------------------------------------
idx = pd.MultiIndex.from_product([ids, MESES.astype(str)], names=["id_contribuinte", "competencia"])
cartoes = pd.DataFrame({"valor_cartao_pix": np.round(eletronico.ravel(), 2)}, index=idx).reset_index()

simples = regime == "SIMPLES"
pgdas = pd.DataFrame({"receita_servicos": np.round(pg_serv.ravel(), 2),
                      "receita_comercio": np.round(pg_com.ravel(), 2)}, index=idx).reset_index()
pgdas = pgdas[np.repeat(simples, T)].reset_index(drop=True)

# arrecadação: ISS declarado (Simples: PGDAS x alíquota efetiva das notas) e pago
aliq_media = np.where(doc_tot > 0, iss_doc / np.maximum(doc_tot, 1), S.aliquota.values[:, None])
iss_decl = np.where(simples[:, None], pg_serv * aliq_media, iss_doc)
pago = np.ones_like(iss_decl)
pago[inadimplente_i] = (rng.random((inadimplente_i.sum(), T)) > 0.3)
arrec = pd.DataFrame({"iss_declarado": np.round(iss_decl.ravel(), 2),
                      "iss_pago": np.round((iss_decl * pago).ravel(), 2)}, index=idx).reset_index()
arrec = arrec[arrec.iss_declarado > 0].reset_index(drop=True)

# declaração de serviços tomados (tomadores obrigados: regime normal + 30% do Simples)
obrigado = (regime == "NORMAL") | (rng.random(N_CONTRIB) < 0.30)
tom = pd.DataFrame({"id_tomador": tomador[pj_local], "id_prestador": ids[c[pj_local]],
                    "competencia": MESES[t[pj_local]].astype(str), "valor_declarado": valor[pj_local]})
tom = tom[obrigado[tom.id_tomador.str[1:].astype(int).values - 1]]
tom = tom.groupby(["id_tomador", "id_prestador", "competencia"], as_index=False).valor_declarado.sum()
tom = tom[rng.random(len(tom)) > 0.05]  # tomadores também esquecem de declarar
tom["valor_declarado"] = tom.valor_declarado.round(2)

ano_ab = rng.integers(1995, 2024, N_CONTRIB)
receita_anual_real = (real_tot.sum(1) + comercio.sum(1)) / (T / 12)
empregados = np.maximum(1, np.round(receita_anual_real / S.rec_por_empregado.values * rng.lognormal(0, 0.3, N_CONTRIB))).astype(int)
area = np.round(np.maximum(15, empregados * rng.lognormal(np.log(20), 0.4, N_CONTRIB)))
cad = pd.DataFrame({
    "id_contribuinte": ids, "razao_social": [f"Empresa {i[1:]} Ltda" for i in ids],
    "cnae": S.cnae, "descricao_cnae": S.descricao_cnae, "item_lc116_cadastro": S.item_lc116,
    "regime": regime, "data_abertura": [f"{a}-{rng.integers(1,13):02d}-01" for a in ano_ab],
    "n_empregados": empregados, "area_m2": area,
})

tip_str = ["|".join(sorted(x)) for x in tipos]
rot = pd.DataFrame({"id_contribuinte": ids, "fraude": fraude.astype(int), "tipologias": tip_str,
                    "intensidade": np.round(intens, 3),
                    "competencia_inicio": [str(MESES[k]) if k < T else "" for k in inicio]})

SAIDA.mkdir(parents=True, exist_ok=True)
cad.to_csv(SAIDA / "contribuintes.csv", index=False)
nf.to_csv(SAIDA / "nfse.csv.gz", index=False, compression="gzip")
tom.to_csv(SAIDA / "servicos_tomados.csv", index=False)
pgdas.to_csv(SAIDA / "pgdas.csv", index=False)
cartoes.to_csv(SAIDA / "cartoes_pix.csv", index=False)
arrec.to_csv(SAIDA / "arrecadacao.csv", index=False)
rot.to_csv(SAIDA / "rotulos.csv", index=False)

print(f"Contribuintes: {N_CONTRIB:,} | fraudadores: {fraude.sum()} ({fraude.mean():.1%})")
print(f"NFS-e emitidas: {len(nf):,} | serviços tomados: {len(tom):,} | PGDAS: {len(pgdas):,}")
print(rot[rot.fraude == 1].tipologias.str.split("|").explode().value_counts().to_string())
