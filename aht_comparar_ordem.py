"""Compara as ordens da fonte quente em série para o AHT de 120 kW."""

from dataclasses import replace

from aht_artigo import (
    EVAPORADOR_PRIMEIRO,
    GERADOR_PRIMEIRO,
    PONTO_INICIAL,
    CondicoesArtigo,
    ParTrabalho,
    avaliar_ciclo,
    dimensionar_areas,
)
from aht_otimizacao import PRINCIPAIS, SHX, area_especifica_ponderada, otimizar_numerico


def comparar_ordens(base, par, ponto_inicial):
    resultados = []
    for ordem in (GERADOR_PRIMEIRO, EVAPORADOR_PRIMEIRO):
        cc = replace(base, ordem_fonte=ordem)
        ponto = otimizar_numerico(cc, par, ponto_inicial)
        ciclo = avaliar_ciclo(ponto, cc, par)
        areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])
        resultados.append((cc, ciclo, areas))
    return resultados


def main():
    par = ParTrabalho(refrigerante="Water", absorvente="LiBr")
    base = CondicoesArtigo()
    casos = (
        (base, PONTO_INICIAL),
        (replace(base, T_fonte_in_C=80.0, T_fonte_out_C=70.0,
                 T_resfriamento_in_C=15.0, T_resfriamento_out_C=25.0),
         (26.0, 69.0, 0.65, base.eps_SHX)),
    )

    for cc_caso, ponto_inicial in casos:
        print(f"\nFonte {cc_caso.T_fonte_in_C:g} → {cc_caso.T_fonte_out_C:g} °C")
        print(f"{'Ordem da fonte':<24} {'A4 [m²]':>9} {'SHX [m²]':>10} {'COP':>8} {'Pond. [m²/kW]':>15}")
        for cc, ciclo, areas in comparar_ordens(cc_caso, par, ponto_inicial):
            ordem = " → ".join(cc.ordem_fonte)
            area4_m2 = sum(areas[nome] for nome in PRINCIPAIS)
            COP = ciclo["potencias"]["COP"]
            ponderada = area_especifica_ponderada(areas, cc)
            print(f"{ordem:<24} {area4_m2:9.2f} {areas[SHX]:10.2f} {COP:8.4f} {ponderada:15.5f}")
            print(f"  Temperatura intermediária da fonte: {ciclo['T_entre_C']:.2f} °C")


if __name__ == "__main__":
    main()
