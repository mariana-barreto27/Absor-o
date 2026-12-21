"""Primeiro modelo de um AHT água/LiBr de dupla absorção."""

from dataclasses import dataclass, replace

from aht_artigo import (
    CondicoesArtigo,
    ParTrabalho,
    balancos_de_energia,
    estados_com_bombas,
    estados_com_trocador,
    estados_equilibrio_artigo,
    fonte_em_serie,
    temperatura_equilibrio_solucao_C,
    vazoes_pelo_absorvedor,
)


@dataclass(frozen=True)
class PontoDoubleLift:
    T_cond_C: float = 32.0
    T_evap_1_C: float = 60.0
    T_evap_2_C: float = 82.0
    x6: float = 0.59
    eps_SHX_1: float = 0.65
    eps_SHX_2: float = 0.65


def calcular_ramo(T_cond_C, T_evap_C, x6, eps_SHX, cc, par):
    estados = estados_equilibrio_artigo(T_cond_C, T_evap_C, x6, cc)
    estados = estados_com_bombas(estados, cc, par)
    estados = estados_com_trocador(estados, eps_SHX, cc, par)
    vazoes = vazoes_pelo_absorvedor(estados, cc)
    return estados, vazoes, balancos_de_energia(estados, vazoes, cc)


def avaliar_double_lift(ponto, cc, par):
    """Calcula os balanços e as diferenças terminais para as condições dadas."""
    if not ponto.T_cond_C < ponto.T_evap_1_C < ponto.T_evap_2_C:
        raise ValueError("A condensação e as evaporações 1 e 2 exigem pressões crescentes.")

    # Fecha-se a carga do absorvedor final e calcula-se a demanda do
    # evaporador 2. O absorvedor 1 fornece integralmente essa potência.
    est_2, vazoes_2, pot_2 = calcular_ramo(
        ponto.T_cond_C, ponto.T_evap_2_C, ponto.x6, ponto.eps_SHX_2, cc, par
    )
    Q_inter_W = pot_2["Q_evaporador_W"]
    cc_1 = replace(cc, Q_abs_W=Q_inter_W)
    est_1, vazoes_1, pot_1 = calcular_ramo(
        ponto.T_cond_C, ponto.T_evap_1_C, ponto.x6, ponto.eps_SHX_1, cc_1, par
    )

    # Os ramos partem de um gerador e de um condensador comuns.
    # Com o mesmo f nos dois ramos, os retornos têm a mesma fração x3.
    # Portanto, somar as cargas de cada ramo fecha o balanço da unidade comum.
    Q_ger_W = pot_1["Q_gerador_W"] + pot_2["Q_gerador_W"]
    Q_evap_1_W = pot_1["Q_evaporador_W"]
    Q_cond_W = pot_1["Q_condensador_W"] + pot_2["Q_condensador_W"]
    W_bombas_W = pot_1["W_bombas_W"] + pot_2["W_bombas_W"]
    Q_fonte_W = Q_ger_W + Q_evap_1_W
    _, T_entre_C = fonte_em_serie(Q_ger_W, Q_evap_1_W, cc)
    primeiro, segundo = cc.ordem_fonte
    T_fonte_C = {
        primeiro: (cc.T_fonte_in_C, T_entre_C),
        segundo: (T_entre_C, cc.T_fonte_out_C),
    }
    T_ger_in_C, T_ger_out_C = T_fonte_C["gerador"]
    T_evap_1_in_C, T_evap_1_out_C = T_fonte_C["evaporador"]

    T_eq_1_C = temperatura_equilibrio_solucao_C(est_1["P_alta_Pa"], ponto.x6)
    T_eq_2_C = temperatura_equilibrio_solucao_C(est_2["P_alta_Pa"], ponto.x6)
    diferencas_K = {
        "Gerador comum": (T_ger_in_C - est_1["T6_C"], T_ger_out_C - est_1["T7_C"]),
        "Condensador comum": (
            ponto.T_cond_C - cc.T_resfriamento_in_C,
            ponto.T_cond_C - cc.T_resfriamento_out_C,
        ),
        "Evaporador 1": (
            T_evap_1_in_C - ponto.T_evap_1_C, T_evap_1_out_C - ponto.T_evap_1_C
        ),
        "Acoplamento entre estágios": (
            T_eq_1_C - ponto.T_evap_2_C, est_1["T3_C"] - ponto.T_evap_2_C
        ),
        "Absorvedor 2": (
            T_eq_2_C - cc.T_processo_out_C, est_2["T3_C"] - cc.T_processo_in_C
        ),
    }
    for nome, (dt1, dt2) in diferencas_K.items():
        if min(dt1, dt2) <= 0:
            raise ValueError(f"{nome}: diferenças terminais de {dt1:.2f} e {dt2:.2f} K.")

    return {
        "estados_1": est_1,
        "estados_2": est_2,
        "vazoes_1": vazoes_1,
        "vazoes_2": vazoes_2,
        "Q_ger_W": Q_ger_W,
        "Q_evap_1_W": Q_evap_1_W,
        "Q_inter_W": Q_inter_W,
        "Q_cond_W": Q_cond_W,
        "W_bombas_W": W_bombas_W,
        "Q_fonte_W": Q_fonte_W,
        "COP": cc.Q_abs_W / Q_fonte_W,
        "residuo_energia_W": Q_fonte_W + W_bombas_W - cc.Q_abs_W - Q_cond_W,
        "T_entre_C": T_entre_C,
        "T_eq_absorvedor_2_C": T_eq_2_C,
        "diferencas_K": diferencas_K,
    }


def main():
    cc = CondicoesArtigo(
        T_fonte_in_C=75.0, T_fonte_out_C=65.0, T_processo_in_C=110.0,
        T_resfriamento_in_C=20.0, T_resfriamento_out_C=30.0, shx_base_quente=True,
    )
    par = ParTrabalho(refrigerante="Water", absorvente="LiBr")
    ponto = PontoDoubleLift()
    resultado = avaliar_double_lift(ponto, cc, par)
    est_1 = resultado["estados_1"]
    est_2 = resultado["estados_2"]

    print("AHT de dupla absorção — ponto de teste")
    print(f"Fonte: {cc.T_fonte_in_C:g} → {cc.T_fonte_out_C:g} °C")
    print(f"Carga útil: {cc.Q_abs_W / 1000:g} kW a {cc.T_processo_out_C:g} °C")
    pressoes_Pa = (est_1["P_baixa_Pa"], est_1["P_alta_Pa"], est_2["P_alta_Pa"])
    valores_kPa = ", ".join(f"{pressao / 1000:.2f}" for pressao in pressoes_Pa)
    print(f"Pressões baixa, intermediária e alta: {valores_kPa} kPa abs")
    print(f"Calor transferido entre estágios: {resultado['Q_inter_W'] / 1000:.2f} kW")
    print(f"Calor no gerador comum: {resultado['Q_ger_W'] / 1000:.2f} kW")
    print(f"Calor externo no evaporador 1: {resultado['Q_evap_1_W'] / 1000:.2f} kW")
    print(f"Calor total da fonte: {resultado['Q_fonte_W'] / 1000:.2f} kW")
    print(f"COP térmico: {resultado['COP']:.4f}")
    print(f"Menor diferença terminal: {min(min(v) for v in resultado['diferencas_K'].values()):.2f} K")
    print(f"Resíduo do balanço de energia: {resultado['residuo_energia_W']:.2e} W")


if __name__ == "__main__":
    main()
