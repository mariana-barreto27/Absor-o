"""Reprodução das otimizações de área do AHT do artigo para o caso de 120 kW."""

from functools import lru_cache
from itertools import product
from math import log, sqrt

import numpy as np
from scipy.optimize import least_squares, minimize

from aht_artigo import (
    PONTO_INICIAL,
    U_W_m2K,
    CondicoesArtigo,
    ParTrabalho,
    avaliar_ciclo,
    dimensionar_areas,
    dmlt_K,
    producao_vapor_kg_s,
)


PRINCIPAIS = ("absorvedor", "condensador", "gerador", "evaporador")
SHX = "trocador_solucao"
# Margem numérica contra diferença nula na DMLT.
DT_MIN_K = 0.01
PARES_SQR = (
    ("evaporador", "absorvedor"),
    ("absorvedor", "gerador"),
    ("gerador", "condensador"),
)


def area_especifica(areas, cc):
    """Área dos quatro trocadores principais por kW útil."""
    return sum(areas[nome] for nome in PRINCIPAIS) / (cc.Q_abs_W / 1000)


def area_especifica_ponderada(areas, cc):
    """Área específica com peso opcional para o SHX."""
    return area_especifica(areas, cc) + cc.peso_area_SHX * areas[SHX] / (
        cc.Q_abs_W / 1000
    )


def limites_numericos(cc):
    # Em ambos os métodos o vetor usa x6 em %, para escalar a busca.
    T_min_C = cc.T_resfriamento_out_C + DT_MIN_K
    T_max_C = cc.T_fonte_max_evap_C - DT_MIN_K
    return (
        (T_min_C, T_max_C),
        (T_min_C, T_max_C),
        (40.0, 68.0),
    )


def temperaturas_terminais(ciclo):
    return np.array([
        dt for par_terminal in ciclo["diferencas_K"].values() for dt in par_terminal
    ])


def otimizar_numerico(cc, par, ponto_inicial=PONTO_INICIAL, *, coeficientes_U=U_W_m2K):
    """Minimiza a área por SLSQP com SHX fixo e diferenças terminais positivas."""
    @lru_cache(maxsize=64)
    def avaliar(T_cond_C, T_evap_C, percentual_x6):
        ponto = (T_cond_C, T_evap_C, percentual_x6 / 100, cc.eps_SHX)
        try:
            return avaliar_ciclo(ponto, cc, par)
        except ValueError:
            # O otimizador pode testar estados fora do domínio das propriedades
            # ou sem circulação termicamente admissível.
            return None

    def diferencas_validas(variaveis):
        ciclo = avaliar(*variaveis)
        if ciclo is None:
            return np.full(10, -1.0)
        return temperaturas_terminais(ciclo) - DT_MIN_K

    def objetivo(variaveis):
        ciclo = avaliar(*variaveis)
        if ciclo is None:
            return 1e6
        # Extensão numérica da função objetivo para tentativas inviáveis.
        # As restrições e a verificação final usam as diferenças originais.
        diferencas = {
            nome: (max(dt1, DT_MIN_K), max(dt2, DT_MIN_K))
            for nome, (dt1, dt2) in ciclo["diferencas_K"].items()
        }
        areas = dimensionar_areas(ciclo["cargas_W"], diferencas, coeficientes_U)
        return area_especifica_ponderada(areas, cc)

    limites = limites_numericos(cc)
    if limites[0][0] >= limites[0][1]:
        raise ValueError("Temperaturas externas incompatíveis com a diferença terminal mínima.")

    def minimizar(inicial):
        return minimize(
            objetivo,
            inicial,
            method="SLSQP",
            jac="3-point",
            bounds=limites,
            constraints=[{"type": "ineq", "fun": diferencas_validas}],
            options={"ftol": 1e-10, "maxiter": 150},
        )

    def convergiu(res):
        return res.success and np.min(diferencas_validas(res.x)) >= -1e-8

    T_cond_C, T_evap_C, x6, _ = ponto_inicial
    resultado = minimizar((T_cond_C, T_evap_C, 100 * x6))
    if not convergiu(resultado):
        # As janelas estreitas da malha tendem a exigir condensação perto
        # da água de resfriamento e evaporação perto do limite da fonte.
        frio, quente = limites[0]
        faixa = quente - frio
        candidatos = product(
            tuple(frio + d for d in (0.10, 0.35, 0.8, 1.5) if d < faixa),
            tuple(quente - d for d in (0.10, 0.35, 0.8, 1.5, 3.0) if d < faixa),
            np.linspace(59.0, 68.0, 37),
        )
        viaveis = [ponto for ponto in candidatos if np.min(diferencas_validas(ponto)) >= 0]
        if viaveis:
            resultado = minimizar(min(viaveis, key=objetivo))
    if not convergiu(resultado):
        raise RuntimeError(f"A otimização numérica não convergiu: {resultado.message}")

    T_cond_C, T_evap_C, percentual_x6 = resultado.x
    return (T_cond_C, T_evap_C, percentual_x6 / 100, cc.eps_SHX)


def residuos_sqr(ponto, ciclo, areas, cc):
    """Resíduos das três razões de área do método SQR."""
    T_cond_C, T_evap_C, _, _ = ponto
    est = ciclo["estados"]
    T_abs_media_C = (est["T3_C"] + ciclo["T_eq_abs_pobre_C"]) / 2
    T_ger_media_C = (est["T6_C"] + est["T7_C"]) / 2
    R_solucao = (T_evap_C - T_cond_C) / (T_abs_media_C - T_ger_media_C)
    R = {
        "absorvedor": R_solucao,
        "condensador": 1.0,
        "gerador": R_solucao,
        "evaporador": 1.0,
    }

    pesos = {}
    for nome in PRINCIPAIS:
        dt1, dt2 = ciclo["diferencas_K"][nome]
        z = dmlt_K(dt1, dt2, nome) / ((dt1 + dt2) / 2)
        eta = ciclo["cargas_W"][nome] / cc.Q_abs_W
        pesos[nome] = sqrt(eta * R[nome] / (U_W_m2K[nome] * z))

    # A_i/A_j deve coincidir com peso_i/peso_j. Resíduo zero em log
    # equivale a igualdade das razões e dá o mesmo peso a erros relativos.
    return np.array([
        log(areas[i] / areas[j]) - log(pesos[i] / pesos[j])
        for i, j in PARES_SQR
    ])


def resolver_sqr(cc, par, ponto_numerico):
    """Resolve as relações SQR com a efetividade do SHX fixada."""
    T_cond_C, T_evap_C, x6, _ = ponto_numerico

    def residuos(variaveis):
        T_cond_teste_C, T_evap_teste_C, percentual_x6 = variaveis
        ponto = (T_cond_teste_C, T_evap_teste_C, percentual_x6 / 100, cc.eps_SHX)
        try:
            ciclo = avaliar_ciclo(ponto, cc, par)
            if np.min(temperaturas_terminais(ciclo)) < DT_MIN_K:
                return np.full(len(PARES_SQR), 1e3)
            areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])
            return residuos_sqr(ponto, ciclo, areas, cc)
        except ValueError:
            return np.full(len(PARES_SQR), 1e3)

    inferiores, superiores = zip(*limites_numericos(cc))
    resultado = least_squares(
        residuos,
        (T_cond_C, T_evap_C, 100 * x6),
        bounds=(inferiores, superiores),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not resultado.success or np.max(np.abs(resultado.fun)) > 1e-7:
        raise RuntimeError(f"As três relações SQR não fecharam: {resultado.message}")

    T_cond_C, T_evap_C, percentual_x6 = resultado.x
    return (T_cond_C, T_evap_C, percentual_x6 / 100, cc.eps_SHX)


def imprimir_linha(rotulo, valores):
    print(f"{rotulo:<36}" + "".join(f"{valor:>14}" for valor in valores))


def main():
    cc = CondicoesArtigo()
    par = ParTrabalho(refrigerante="Water", absorvente="LiBr")
    ponto_numerico = otimizar_numerico(cc, par)
    ponto_sqr = resolver_sqr(cc, par, ponto_numerico)
    pontos = (PONTO_INICIAL, ponto_numerico, ponto_sqr)
    ciclos = [avaliar_ciclo(ponto, cc, par) for ponto in pontos]
    areas = [dimensionar_areas(c["cargas_W"], c["diferencas_K"]) for c in ciclos]

    print(f"Caso de referência: {cc.Q_abs_W / 1000:.0f} kW úteis")
    print(f"Produção de vapor saturado: {producao_vapor_kg_s(cc) * 3600:.2f} kg/h")
    imprimir_linha("Resultado", ("Inicial", "MIN/MAX*", "SQR"))
    rotulos_ponto = ("T_cond (°C)", "T_evap (°C)", "LiBr em 6 (%)", "Efetividade SHX")
    for indice, rotulo in enumerate(rotulos_ponto):
        escala = 100 if indice == 2 else 1
        imprimir_linha(rotulo, (f"{ponto[indice] * escala:.4f}" for ponto in pontos))

    for nome in (*PRINCIPAIS, SHX):
        imprimir_linha(f"{nome} (m²)", (f"{a[nome]:.3f}" for a in areas))
    imprimir_linha("Área dos quatro principais (m²)", (
        f"{sum(a[nome] for nome in PRINCIPAIS):.3f}" for a in areas
    ))
    imprimir_linha("Área física total (m²)", (f"{sum(a.values()):.3f}" for a in areas))
    imprimir_linha("Área principal (m²/kW)", (f"{area_especifica(a, cc):.5f}" for a in areas))
    imprimir_linha("Área ponderada (m²/kW)", (
        f"{area_especifica_ponderada(a, cc):.5f}" for a in areas
    ))
    imprimir_linha("COP térmico", (f"{c['potencias']['COP']:.5f}" for c in ciclos))
    imprimir_linha("Menor diferença terminal (K)", (
        f"{min(temperaturas_terminais(c)):.3f}" for c in ciclos
    ))

    print("\nParticipação na área física total de cada caso")
    imprimir_linha("Trocador", ("Inicial", "MIN/MAX*", "SQR"))
    for nome in (*PRINCIPAIS, SHX):
        imprimir_linha(nome, (f"{100 * a[nome] / sum(a.values()):.2f}%" for a in areas))
    print("\n*Função objetivo MIN/MAX do artigo resolvida com SLSQP no Python.")
    print("MIN/MAX e SQR usam a mesma efetividade fixa no SHX.")


if __name__ == "__main__":
    main()
