from dataclasses import replace
from math import log1p
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from scipy.optimize import brentq

try:
    from hpdac.utils.plotstyle import MM
except ModuleNotFoundError as erro:
    if erro.name not in {"hpdac", "hpdac.utils", "hpdac.utils.plotstyle"}:
        raise
    # O guia HP-DAC autoriza usar a célula oficial de estilo fora do pacote.
    from hpdac_plotstyle import MM

from aht_artigo import (
    CondicoesArtigo,
    ParTrabalho,
    avaliar_ciclo,
    dimensionar_areas,
    pressao_saturacao_agua_Pa,
    temperatura_equilibrio_solucao_C,
)
from aht_otimizacao import area_especifica, limites_numericos, otimizar_numerico


T_fonte = (75, 80, 85, 90, 95)
T_resf = (10, 15, 20, 25, 30)


def teto_termico_absorvedor_C(cc):
    """Teto de equilíbrio do absorvedor, nas duas extremidades se isotérmico."""
    # Admite diferenças terminais nulas nesses limites para calcular
    # um teto mais favorável que qualquer ponto com área finita.
    P_baixa_min = pressao_saturacao_agua_Pa(cc.T_resfriamento_out_C)
    P_alta_max = pressao_saturacao_agua_Pa(cc.T_fonte_max_evap_C)
    x_min, x_max = (valor / 100 for valor in limites_numericos(cc)[2])

    # Na menor pressão baixa possível, a temperatura da fonte na entrada
    # limita o teor de LiBr que o gerador pode atingir no ponto 6.
    def diferenca_gerador(x):
        return cc.T_fonte_in_C - temperatura_equilibrio_solucao_C(P_baixa_min, x)

    if diferenca_gerador(x_min) < 0:
        return None
    if diferenca_gerador(x_max) < 0:
        x_max = brentq(diferenca_gerador, x_min, x_max)

    x_rica_em_agua = (cc.f - 1) / cc.f * x_max
    if cc.T_processo_in_C == cc.T_processo_out_C:
        return temperatura_equilibrio_solucao_C(P_alta_max, x_rica_em_agua)
    return temperatura_equilibrio_solucao_C(P_alta_max, x_max)


T_REFERENCIA_EXERGIA_K = 25.0 + 273.15


def cop_equivalente_exergia(cc, potencias):
    """Razão calor útil/exergia de entrada, com referência fixa de 25 °C.

    A fonte é uma corrente sensível com capacidade térmica constante.
    À exergia da fonte soma-se o trabalho das duas bombas.
    """
    T_saida_K = cc.T_fonte_out_C + 273.15
    queda_K = cc.T_fonte_in_C - cc.T_fonte_out_C
    if queda_K <= 0 or T_saida_K < T_REFERENCIA_EXERGIA_K:
        raise ValueError("A fonte deve resfriar sem ficar abaixo da referência de exergia.")
    fator_exergia = 1 - T_REFERENCIA_EXERGIA_K * log1p(queda_K / T_saida_K) / queda_K
    exergia_entrada_W = potencias["Q_fonte_W"] * fator_exergia + potencias["W_bombas_W"]
    if exergia_entrada_W <= 0:
        raise ValueError("A entrada de exergia precisa ser positiva.")
    return cc.Q_abs_W / exergia_entrada_W


def calcular_malha(base=None, *, incluir_calor=False, incluir_cop_equivalente=False,
                   incluir_status=False):
    if base is None:
        base = CondicoesArtigo()
    par = ParTrabalho("Water", "LiBr")
    area = np.full((len(T_fonte), len(T_resf)), np.nan)
    cop = np.full_like(area, np.nan)
    calor = np.full_like(area, np.nan)
    cop_equivalente = np.full_like(area, np.nan)
    status = np.full(area.shape, "sem_convergencia", dtype=object)

    for i, fonte in enumerate(T_fonte):
        for j, resf in enumerate(T_resf):
            cc = replace(
                base,
                T_fonte_in_C=fonte,
                T_fonte_out_C=fonte - 10,
                T_resfriamento_in_C=resf,
                T_resfriamento_out_C=resf + 10,
            )

            # Estimativa inicial adaptada às condições de cada cenário.
            # Aqui x6 é fração mássica: 0,615 significa 61,5%.
            ponto_inicial = (resf + 11.0, fonte - 13.0, 0.627, cc.eps_SHX)

            try:
                teto_C = teto_termico_absorvedor_C(cc)
                cenario = f"Fonte {fonte} °C, resfriamento {resf} °C"
                if teto_C is None:
                    status[i, j] = "limite_equilibrio_gerador"
                    print(f"{cenario}: fonte abaixo do equilíbrio no gerador.")
                    continue
                if teto_C <= cc.T_processo_out_C:
                    status[i, j] = "limite_equilibrio_absorvedor"
                    print(
                        f"{cenario}: limite de equilíbrio no absorvedor de "
                        f"{teto_C:.2f} °C, abaixo dos {cc.T_processo_out_C:g} °C exigidos.",
                        flush=True,
                    )
                    continue
                ponto = otimizar_numerico(cc, par, ponto_inicial)
                ciclo = avaliar_ciclo(ponto, cc, par)
                areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])
            except (ValueError, RuntimeError) as erro:
                print(f"Fonte {fonte} °C, resfriamento {resf} °C: {erro}", flush=True)
                continue

            area[i, j] = area_especifica(areas, cc)
            cop[i, j] = ciclo["potencias"]["COP"]
            calor[i, j] = ciclo["potencias"]["Q_fonte_W"] / 1000
            if incluir_cop_equivalente:
                cop_equivalente[i, j] = cop_equivalente_exergia(cc, ciclo["potencias"])
            status[i, j] = "convergiu"

    matrizes = (area, cop, calor) if incluir_calor else (area, cop)
    if incluir_cop_equivalente:
        matrizes += (cop_equivalente,)
    return (*matrizes, status) if incluir_status else matrizes


def salvar_mapa(dados, unidade, niveis, marcas_escala, formato, nome, *, titulo=None):
    if not np.isfinite(dados).any():
        raise ValueError(f"{nome}: nenhum cenário calculado para desenhar o mapa.")

    fig, ax = plt.subplots(figsize=(190 * MM, 120 * MM))
    valores = np.ma.masked_invalid(dados)
    cmap = plt.colormaps["cividis"].with_extremes(bad="#eeeeee")
    mapa = ax.pcolormesh(
        T_resf, T_fonte, valores, shading="nearest", cmap=cmap,
        norm=BoundaryNorm(niveis, cmap.N), edgecolors="#ffffff", linewidth=0.35,
    )
    fig.colorbar(mapa, ax=ax, label=unidade, ticks=marcas_escala,
                 format=lambda valor, _: format(valor, formato))
    ax.set(
        xlabel=r"Cooling water inlet temperature [$^{\circ}$C]",
        ylabel=r"Heat source inlet temperature [$^{\circ}$C]",
        xticks=T_resf,
        yticks=T_fonte,
        aspect="equal",
    )
    if titulo:
        ax.set_title(titulo)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color="gray")

    for (i, j), valor in np.ndenumerate(dados):
        if np.isfinite(valor):
            rotulo = format(valor, formato)
            r, g, b, _ = mapa.cmap(mapa.norm(valor))
            cor = "black" if 0.299*r + 0.587*g + 0.114*b > 0.57 else "white"
        else:
            rotulo, cor = "—", "black"
        ax.text(T_resf[j], T_fonte[i], rotulo, ha="center", va="center", color=cor)

    saida = Path(nome)
    fig.savefig(saida.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(saida.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def salvar_mapa_cop_equivalente(dados, destino):
    valores = dados[np.isfinite(dados)]
    if not valores.size:
        raise ValueError("Nenhum ponto viável para o mapa de COP equivalente.")
    inferior, superior = valores.min(), valores.max()
    if inferior == superior:
        inferior, superior = inferior - 0.01, superior + 0.01
    niveis = np.linspace(inferior, superior, 9)
    salvar_mapa(dados, "Equivalent COP [kW heat / kW exergy]", niveis, niveis[::2],
                ".2f", destino, titulo="Exergy reference temperature: 25 °C")


if __name__ == "__main__":
    area, cop, calor, cop_eq = calcular_malha(incluir_calor=True, incluir_cop_equivalente=True)
    print(f"Cenários com solução encontrada: {np.isfinite(area).sum()} de {area.size}")
    salvar_mapa(
        area, r"Specific heat transfer area [m$^2$ kW$^{-1}$]",
        (0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0, 1.4, 2.0, 2.8),
        (0.2, 0.4, 0.6, 0.8, 1.4, 2.0), ".3f", "aht_specific_area",
    )
    salvar_mapa(
        cop, "Thermal coefficient of performance [-]",
        np.linspace(0.475, 0.500, 11),
        (0.480, 0.485, 0.490), ".4f", "aht_cop",
    )
    salvar_mapa_cop_equivalente(cop_eq, "aht_cop_equivalente")
    niveis_calor = np.linspace(np.nanmin(calor) - 0.1, np.nanmax(calor) + 0.1, 7)
    salvar_mapa(calor, "Required waste heat [kW]", niveis_calor, niveis_calor[::2],
                ".1f", "aht_calor_residual")
