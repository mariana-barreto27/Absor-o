"""Executa a análise termodinâmica e energética e exporta dados auditáveis."""

import argparse
import csv
from dataclasses import replace
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from CoolProp.CoolProp import PropsSI

from aht_artigo import (
    PONTO_INICIAL,
    U_W_m2K,
    CondicoesArtigo,
    ParTrabalho,
    avaliar_ciclo,
    dimensionar_areas,
    dmlt_K,
    flash_valvula,
    pressao_saturacao_agua_Pa,
    producao_vapor_kg_s,
    temperatura_equilibrio_solucao_C,
)
from aht_otimizacao import PRINCIPAIS, area_especifica, otimizar_numerico, resolver_sqr
from aht_varredura import (
    T_fonte, T_resf, calcular_malha, salvar_mapa, salvar_mapa_cop_equivalente,
)
from ciclos_alternativos import ParametrosCiclos, modelo_cascata, modelo_hthp, modelo_orc
from hpdac_plotstyle import COLORS, MM


# Paper_AHT_v2 (2).pdf, Tabela 2 e Apêndice C.
ESTADOS_REFERENCIA = (78.15, 97.15, 123.64, 116.09, 85.89, 85.88, 78.20, 36, 36, 76.77)
AREAS_REFERENCIA = {"min_max": 55.80, "sqr": 58.20}
ENTALPIAS_REFERENCIA = (223.9, 223.9, 277.1, 276.5, 219.5, 219.5, 2646.6, 150.8, 150.9, 2637.6)
PARTICIPACOES_REFERENCIA = {"min_max": (28.8, 13.9, 25.1, 26.5), "sqr": (27.8, 20.9, 21.7, 24.2)}
ALTERNATIVAS = ("aht", "orc_hthp", "orc_cascata", "orc_vapor_eletrico")


def exportar_csv(caminho, linhas):
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def conferir_aht(cc, par, destino):
    min_max = otimizar_numerico(cc, par)
    sqr = resolver_sqr(cc, par, min_max)
    linhas = []
    estados = []
    distribuicao = []
    dimensionamento = []
    for metodo, ponto in (("apendice_c", PONTO_INICIAL), ("min_max", min_max), ("sqr", sqr)):
        ciclo = avaliar_ciclo(ponto, cc, par)
        areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])
        principal = area_especifica(areas, cc) * cc.Q_abs_W / 1000
        ref = AREAS_REFERENCIA.get(metodo)
        for nome, (dt1, dt2) in ciclo["diferencas_K"].items():
            dimensionamento.append(dict(caso=metodo, trocador=nome, carga_kW=ciclo["cargas_W"][nome] / 1000,
                                         delta_T_1_K=dt1, delta_T_2_K=dt2, dmlt_K=dmlt_K(dt1, dt2, nome),
                                         UA_W_K=U_W_m2K[nome] * areas[nome], area_m2=areas[nome]))
        linhas.append(dict(
            caso=metodo, T_cond_C=ponto[0], T_evap_C=ponto[1], x6=ponto[2], eps_SHX=ponto[3],
            **{f"area_{nome}_m2": area for nome, area in areas.items()},
            area_principal_m2=principal, area_total_m2=sum(areas.values()),
            area_especifica_m2_kW=area_especifica(areas, cc),
            area_referencia_artigo_m2=ref, delta_area_m2=principal - ref if ref else None,
            vapor_kg_h=3600 * producao_vapor_kg_s(cc), **ciclo["potencias"],
        ))
        if metodo in PARTICIPACOES_REFERENCIA:
            for nome, ref_pct in zip(PRINCIPAIS, PARTICIPACOES_REFERENCIA[metodo]):
                distribuicao.append(dict(
                    metodo=metodo, trocador=nome, artigo_pct=ref_pct,
                    base_quatro_pct=100 * areas[nome] / principal,
                    base_cinco_pct=100 * areas[nome] / sum(areas.values()),
                ))
        est, vazoes = ciclo["estados"], ciclo["vazoes"]
        T1, x1_liquido, q1 = flash_valvula(est, par)
        for i, T_ref in enumerate(ESTADOS_REFERENCIA, 1):
            baixa = i in (1, 6, 7, 8)
            pressao = est["P_baixa_Pa" if baixa else "P_alta_Pa"] / 1000
            x = est["x3"] if i <= 3 else est["x6"] if i <= 6 else 0.0
            vazao = "rica" if i <= 3 else "pobre" if i <= 6 else "ref"
            T = T1 if i == 1 else est[f"T{i}_C"]
            fixo = metodo == "apendice_c"
            m = vazoes[f"m_{vazao}_kg_s"]
            estados.append(dict(
                caso=metodo, estado=i, T_C=T,
                T_referencia_artigo_C=T_ref if fixo else None,
                delta_T_K=T - T_ref if fixo else None,
                p_kPa=pressao, p_referencia_artigo_kPa=(5.948 if baixa else 41.541) if fixo else None,
                x_LiBr=x, x_referencia_artigo=(0.5852 if i <= 3 else 0.627 if i <= 6 else 0) if fixo else None,
                m_kg_s=m, m_referencia_artigo_kg_s={"rica": 0.765, "pobre": 0.714, "ref": 0.051}[vazao] if fixo else None,
                h_J_kg=est[f"h{i}_J_kg"],
                h_referencia_artigo_J_kg=1000 * ENTALPIAS_REFERENCIA[i - 1] if fixo else None,
                x_LiBr_liquido_flash=x1_liquido if i == 1 else None,
                fracao_vapor_flash=q1 if i == 1 else None,
            ))
    exportar_csv(destino / "aht_referencia.csv", linhas)
    exportar_csv(destino / "aht_estados.csv", estados)
    exportar_csv(destino / "aht_distribuicao_area.csv", distribuicao)
    exportar_csv(destino / "aht_dimensionamento.csv", dimensionamento)
    exportar_csv(destino / "aht_estados_externos.csv", estados_externos(cc, avaliar_ciclo(PONTO_INICIAL, cc, par)))
    return min_max


def estados_externos(cc, ciclo):
    """Estados 11 a 18 do Apêndice C. Pressão do vapor pela saturação."""
    pot = ciclo["potencias"]
    T_vapor_K = cc.T_processo_out_C + 273.15
    p_vapor = pressao_saturacao_agua_Pa(cc.T_processo_out_C)
    m_vapor = producao_vapor_kg_s(cc)

    def h_agua(T_C):
        return PropsSI("Hmass", "T", T_C + 273.15, "P", 300_000, "Water")

    T_fonte = (cc.T_fonte_in_C, ciclo["T_entre_C"], ciclo["T_entre_C"], cc.T_fonte_out_C)
    T_resf = (cc.T_resfriamento_in_C, cc.T_resfriamento_out_C)
    m_fonte = pot["Q_fonte_W"] / (h_agua(T_fonte[0]) - h_agua(T_fonte[-1]))
    m_resf = pot["Q_condensador_W"] / (h_agua(T_resf[1]) - h_agua(T_resf[0]))
    valores = [(cc.T_processo_out_C, p_vapor, PropsSI("Hmass", "T", T_vapor_K, "Q", q, "Water"), m_vapor)
               for q in (0, 1)]
    valores += [(T, 300_000, h_agua(T), m_fonte) for T in T_fonte]
    valores += [(T, 300_000, h_agua(T), m_resf) for T in T_resf]
    temperaturas_ref = (120, 120, 90, 85.13, 85.13, 80, 25, 35)
    entalpias_ref = (503.8, 2705.9, 377.2, 356.8, 356.8, 335.2, 105.1, 146.9)
    vazoes_ref = (0.054, 0.054, 5.887, 5.887, 5.887, 5.887, 3.046, 3.046)
    return [
        dict(estado=i, T_C=T, p_kPa=p / 1000, h_kJ_kg=h / 1000, m_kg_s=m,
             T_artigo_C=T_ref, p_artigo_kPa=300, h_artigo_kJ_kg=h_ref, m_artigo_kg_s=m_ref)
        for i, ((T, p, h, m), T_ref, h_ref, m_ref) in
        enumerate(zip(valores, temperaturas_ref, entalpias_ref, vazoes_ref), 11)
    ]


def diagramas_duhring(cc, par, destino):
    dados = []
    for fonte, area_ref in ((90, 36.0), (80, 129.2)):
        caso = replace(cc, T_fonte_in_C=fonte, T_fonte_out_C=fonte - 10,
                       T_resfriamento_in_C=15, T_resfriamento_out_C=25)
        ponto = otimizar_numerico(caso, par, (28, fonte - 13, 0.62, cc.eps_SHX))
        ciclo = avaliar_ciclo(ponto, caso, par)
        areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])
        dados.append(dict(fonte_C=fonte, area_principal_m2=sum(areas[n] for n in PRINCIPAIS),
                          area_total_m2=sum(areas.values()), area_referencia_artigo_m2=area_ref))
        T_sat = np.linspace(15, 85, 100)
        pressoes = [pressao_saturacao_agua_Pa(T) for T in T_sat]
        fig, ax = plt.subplots(figsize=(172 * MM, 110 * MM))
        for x in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            linha = [temperatura_equilibrio_solucao_C(p, x) for p in pressoes]
            ax.plot(linha, T_sat, color="0.68", lw=0.7, marker="None", linestyle="-")
            ax.annotate(f"{x:.0%}", (linha[-1], T_sat[-1]), xytext=(0, 4),
                        textcoords="offset points", fontsize=8)
        ax.plot(T_sat, T_sat, color="0.68", lw=0.7, marker="None", linestyle="-")
        est = ciclo["estados"]
        for p, T, cor, rotulo in (
            (est["P_baixa_Pa"], ponto[0], COLORS[0], "Desorption equilibrium"),
            (est["P_alta_Pa"], ponto[1], COLORS[2], "Absorption equilibrium"),
        ):
            extremos = [temperatura_equilibrio_solucao_C(p, est[k]) for k in ("x3", "x6")]
            ax.plot(extremos, (T, T), marker="o", linestyle="-", color=cor, label=rotulo)
        T_abs = (est["T3_C"] + ciclo["T_eq_abs_pobre_C"]) / 2
        T_des = (est["T6_C"] + est["T7_C"]) / 2
        T_cond, T_evap = ponto[:2]
        ax.plot((T_cond, T_evap, T_abs, T_des, T_cond), (T_cond, T_evap, T_evap, T_cond, T_cond),
                color=COLORS[2], linestyle="-", marker="None", label="Mean cycle temperatures")
        ax.axvspan(15, 25, color=COLORS[1], alpha=0.20)
        ax.axvspan(fonte - 10, fonte, color=COLORS[5], alpha=0.22)
        ax.axvline(caso.T_processo_out_C, color=COLORS[2], alpha=0.45, linestyle=":")
        T1, _, _ = flash_valvula(est, par)
        pontos = {
            i: (T1 if i == 1 else est[f"T{i}_C"], ponto[0] if i in (1, 6, 7, 8) else ponto[1])
            for i in range(1, 11)
        }
        for percurso, cor, nome in (
            ((1, 6, 5, 4, 3, 2, 1), COLORS[0], "LiBr solution"),
            ((7, 8, 9, 10), COLORS[2], "Water refrigerant"),
        ):
            xs, ys = zip(*(pontos[i] for i in percurso))
            ax.plot(xs, ys, linestyle="--", lw=1, marker="None", color=cor, label=nome)
        for i, coordenadas in pontos.items():
            ax.annotate(str(i), coordenadas, xytext=(3, 4 if i != 7 else -11),
                        textcoords="offset points", fontsize=7)
        ax.set(xlabel="Working fluid temperature [°C]", ylabel="Water saturation temperature [°C]",
               title=f"Heat source {fonte} °C · Cooling water 15 °C")
        ax.legend(loc="lower right")
        fig.savefig(destino / f"duhring_{fonte}.pdf")
        plt.close(fig)
    exportar_csv(destino / "duhring_areas.csv", dados)


def sensibilidade_U(cc, par, min_max, destino):
    ciclo = avaliar_ciclo(min_max, cc, par)
    nominal = area_especifica(dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"]), cc)
    linhas = []
    maiores_desvios = []
    desvios_centrais = []
    for componente in PRINCIPAIS:
        desvios = []
        for fator in (0.90, 1.10):
            coeficientes = {**U_W_m2K, componente: U_W_m2K[componente] * fator}
            ponto = otimizar_numerico(cc, par, min_max, coeficientes_U=coeficientes)
            ciclo = avaliar_ciclo(ponto, cc, par)
            areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"], coeficientes)
            valor = area_especifica(areas, cc)
            desvios.append(100 * (valor / nominal - 1))
            linhas.append(dict(componente=componente, fator=fator, area_m2_kW=valor,
                               area_nominal_m2_kW=nominal, delta_pct=desvios[-1]))
        maiores_desvios.append(max(map(abs, desvios)))
        desvios_centrais.append(abs(desvios[0] - desvios[1]) / 2)
    rss_envelope = sqrt(sum(desvio**2 for desvio in maiores_desvios))
    rss_central = sqrt(sum(desvio**2 for desvio in desvios_centrais))
    for metodo, rss in (("RSS_central", rss_central), ("RSS_envelope", rss_envelope)):
        linhas.append(dict(componente=metodo, fator=None, area_m2_kW=None,
                           area_nominal_m2_kW=nominal, delta_pct=rss))
    exportar_csv(destino / "sensibilidade_U.csv", linhas)
    fig, ax = plt.subplots(figsize=(172 * MM, 100 * MM))
    posicoes = np.arange(len(PRINCIPAIS))
    ax.barh(posicoes - 0.18, [linha["delta_pct"] for linha in linhas[:-2:2]],
            height=0.34, color=COLORS[0], label="U −10%")
    ax.barh(posicoes + 0.18, [linha["delta_pct"] for linha in linhas[1:-2:2]],
            height=0.34, color=COLORS[2], label="U +10%")
    ax.set(yticks=posicoes, yticklabels=("Absorber", "Condenser", "Generator", "Evaporator"),
           xlabel="Change in specific area [%]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2)
    fig.savefig(destino / "sensibilidade_U.pdf")
    plt.close(fig)


def alternativas(cc, parametros, calor_aht_kW):
    """Calor externo para 120 kW úteis, com as potências explicitadas em kW."""
    carga = cc.Q_abs_W / 1000
    fonte, fonte_out = cc.T_fonte_in_C, cc.T_fonte_out_C
    resf, resf_out = cc.T_resfriamento_in_C, cc.T_resfriamento_out_C
    processo = cc.T_processo_out_C
    orc = modelo_orc(fonte, fonte_out, resf, resf_out, parametros)
    single = modelo_hthp(fonte, fonte_out, processo, parametros)
    # A cascata toma calor de uma fonte de baixa temperatura independente.
    # Para comparação, sua queda térmica é igual à subida da água de resfriamento.
    cascata = modelo_cascata(resf, 2 * resf - resf_out, processo, parametros)
    W_single, W_cascata = carga / single["cop"], carga / cascata["cop"]
    return dict(
        aht=calor_aht_kW,
        orc_hthp=W_single / orc["eta"] + carga - W_single,
        orc_cascata=W_cascata / orc["eta"],
        orc_vapor_eletrico=carga / (orc["eta"] * parametros.eta_gerador_eletrico),
        orc_eta=orc["eta"], orc_carnot=orc["carnot"], orc_eta_II=orc["eta_II"],
        single_cop=single["cop"], single_carnot=single["carnot"], single_eta_II=single["eta_II"],
        cascata_cop=cascata["cop"], cascata_carnot=cascata["carnot"], cascata_eta_II=cascata["eta_II"],
        cascata_T_intermediaria_C=cascata["intermediaria_C"],
        single_compressor_kW=W_single, cascata_compressores_kW=W_cascata,
        cascata_fonte_baixa_kW=carga - W_cascata,
        orc_para_hthp_kW=W_single / orc["eta"], hthp_calor_fonte_kW=carga - W_single,
        gerador_eletrico_kW=carga / parametros.eta_gerador_eletrico,
    )


def mapa(matriz, rotulo, formato, caminho, *, titulo=None):
    niveis = np.linspace(np.nanmin(matriz), np.nanmax(matriz), 9)
    if niveis[0] == niveis[-1]:
        niveis += np.linspace(-0.1, 0.1, len(niveis))
    salvar_mapa(matriz, rotulo, niveis, niveis[::2], formato, caminho, titulo=titulo)


def varrer(cc, parametros, destino):
    area, cop, calor, cop_eq, status = calcular_malha(
        cc, incluir_calor=True, incluir_cop_equivalente=True, incluir_status=True,
    )
    mapa(area, "Specific heat transfer area [m²/kW]", ".3f", destino / "aht_area")
    mapa(cop, "Thermal coefficient of performance [−]", ".4f", destino / "aht_cop")
    salvar_mapa_cop_equivalente(cop_eq, destino / "aht_cop_equivalente")
    linhas = []
    for i, fonte in enumerate(T_fonte):
        for j, resf in enumerate(T_resf):
            caso = replace(cc, T_fonte_in_C=fonte, T_fonte_out_C=fonte - 10,
                           T_resfriamento_in_C=resf, T_resfriamento_out_C=resf + 10)
            linhas.append(dict(fonte_C=fonte, resfriamento_C=resf,
                               aht_area_m2_kW=area[i, j], aht_cop=cop[i, j],
                               aht_status=status[i, j],
                               aht_cop_equivalente=cop_eq[i, j],
                               **alternativas(caso, parametros, calor[i, j])))
    exportar_csv(destino / "mapas.csv", linhas)
    rotulos = ("AHT", "ORC + single-stage HTHP", "ORC + cascade HTHP", "ORC + electric steam generator")
    for nome, rotulo in zip(ALTERNATIVAS, rotulos):
        matriz = np.array([linha[nome] for linha in linhas]).reshape(calor.shape)
        formato = ".1f" if nome == "aht" else ".0f"
        mapa(matriz, "Required waste heat [kW]", formato, destino / f"calor_{nome}", titulo=rotulo)


def sensibilidade_ciclos(cc, parametros, calor_aht, destino):
    nominal = alternativas(cc, parametros, calor_aht)
    exportar_csv(destino / "alternativas_referencia.csv", [nominal])
    fig, ax = plt.subplots(figsize=(172 * MM, 100 * MM))
    ciclos = ("orc", "single", "cascata")
    posicoes = np.arange(len(ciclos))
    eta = [100 * nominal[f"{ciclo}_eta_II"] for ciclo in ciclos]
    barras = ax.barh(posicoes, eta, color=COLORS[0])
    ax.bar_label(barras, fmt="%.1f%%", padding=4)
    ax.set(xlim=(0, 100), yticks=posicoes, yticklabels=("ORC", "Single-stage HTHP", "Cascade HTHP"),
           xlabel="Performance relative to Carnot [%]")
    fig.savefig(destino / "comparacao_carnot.pdf")
    plt.close(fig)
    referencias = {"aht": 247, "orc_hthp": 438, "orc_cascata": 907, "orc_vapor_eletrico": 1970}
    exportar_csv(destino / "comparacao_calor_artigo.csv", [
        dict(alternativa=nome, artigo_kW=ref, modelo_kW=nominal[nome],
             delta_kW=nominal[nome] - ref, delta_pct=100 * (nominal[nome] / ref - 1))
        for nome, ref in referencias.items()
    ])

    linhas = []
    deslocamentos = {
        "approach_K": 2.5, "superaquecimento_K": 2.5, "subresfriamento_K": 2.5,
        "delta_externo_K": 2.5,
    }
    nomes = ("eta_turbina", "eta_bomba", "eta_compressor", "eps_IHX", *deslocamentos)
    metricas = ("orc_eta", "single_cop", "cascata_cop", *ALTERNATIVAS[1:])
    for nome in nomes:
        base = 10.0 if nome == "delta_externo_K" else getattr(parametros, nome)
        delta = deslocamentos.get(nome, 0.1 * base)
        for sinal in (-1, 1):
            valor = base + sinal * delta
            caso, parametros_teste = cc, parametros
            if nome == "delta_externo_K":
                caso = replace(cc, T_fonte_out_C=cc.T_fonte_in_C - valor,
                               T_resfriamento_out_C=cc.T_resfriamento_in_C + valor)
            else:
                parametros_teste = replace(parametros, **{nome: valor})
            alterado = alternativas(caso, parametros_teste, calor_aht)
            linhas.append(dict(parametro=nome, limite="inferior" if sinal < 0 else "superior",
                               valor=valor, **{
                metrica: 100 * (alterado[metrica] / nominal[metrica] - 1)
                for metrica in metricas
            }))
    exportar_csv(destino / "sensibilidade_ciclos_pct.csv", linhas)
    rss = dict(parametro="RSS", limite="", valor=None)
    for metrica in metricas:
        rss[metrica] = sqrt(sum(
            max(abs(linhas[i][metrica]), abs(linhas[i + 1][metrica])) ** 2
            for i in range(0, len(linhas), 2)
        ))
    exportar_csv(destino / "sensibilidade_ciclos_rss_pct.csv", [rss])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destino", type=Path, help="Pasta de destino dos relatórios e gráficos")
    destino = parser.parse_args().destino
    destino.mkdir(parents=True, exist_ok=True)
    cc, par, parametros = CondicoesArtigo(), ParTrabalho("Water", "LiBr"), ParametrosCiclos()
    min_max = conferir_aht(cc, par, destino)
    diagramas_duhring(cc, par, destino)
    sensibilidade_U(cc, par, min_max, destino)
    aht_kW = avaliar_ciclo(min_max, cc, par)["potencias"]["Q_fonte_W"] / 1000
    sensibilidade_ciclos(cc, parametros, aht_kW, destino)
    varrer(cc, parametros, destino)


if __name__ == "__main__":
    main()
