from dataclasses import dataclass
from math import isclose, log1p

from CoolProp.CoolProp import PropsSI
from scipy.optimize import brentq


GERADOR_PRIMEIRO = ("gerador", "evaporador")
EVAPORADOR_PRIMEIRO = ("evaporador", "gerador")


@dataclass
class CondicoesArtigo:
    Q_abs_W: float = 120_000.0

    T_processo_in_C: float = 120.0
    T_processo_out_C: float = 120.0

    T_fonte_in_C: float = 90.0
    T_fonte_out_C: float = 80.0

    T_resfriamento_in_C: float = 25.0
    T_resfriamento_out_C: float = 35.0

    f: float = 15.0
    eta_bomba: float = 0.50       # Ambas as bombas
    peso_area_SHX: float = 0.0
    eps_SHX: float = 0.80
    shx_base_quente: bool = False
    ordem_fonte: tuple[str, str] = GERADOR_PRIMEIRO

    def __post_init__(self):
        if self.ordem_fonte not in (GERADOR_PRIMEIRO, EVAPORADOR_PRIMEIRO):
            raise ValueError("A fonte deve passar em série pelo gerador e pelo evaporador.")

    @property
    def T_fonte_max_evap_C(self):
        """Limite externo superior para a temperatura de evaporação."""
        if self.ordem_fonte == EVAPORADOR_PRIMEIRO:
            return self.T_fonte_in_C
        return self.T_fonte_out_C


# T_cond [°C], T_evap [°C], x6 [kg LiBr/kg solução], efetividade do SHX.
PONTO_INICIAL = (36.0, 76.77, 0.627, 0.80)

# Coeficientes da seção 2.2, em W/(m² K)
U_W_m2K = {
    "absorvedor": 1000.0,
    "gerador": 1500.0,
    "evaporador": 1500.0,
    "condensador": 3700.0,
    "trocador_solucao": 1300.0,
}

def fonte_em_serie(Q_gerador_W, Q_evaporador_W, cc):
    """Calcula m_dot*cp da fonte e a temperatura entre os equipamentos."""
    Q_fonte_W = Q_gerador_W + Q_evaporador_W
    C_fonte_W_K = Q_fonte_W / (cc.T_fonte_in_C - cc.T_fonte_out_C)
    cargas_W = {"gerador": Q_gerador_W, "evaporador": Q_evaporador_W}
    Q_primeiro_W = cargas_W[cc.ordem_fonte[0]]
    T_entre_C = cc.T_fonte_in_C - Q_primeiro_W / C_fonte_W_K

    return C_fonte_W_K, T_entre_C


def pressao_saturacao_agua_Pa(T_C):
    return PropsSI("P", "T", T_C + 273.15, "Q", 0, "Water")


def temperatura_equilibrio_solucao_C(P_Pa, x_LiBr):
    fluido = f"INCOMP::LiBr[{x_LiBr}]"

    def residuo(T_C):
        P_eq_Pa = PropsSI("P", "T", T_C + 273.15, "Q", 0, fluido)
        return P_eq_Pa - P_Pa

    return brentq(residuo, 0.0, 200.0)


def estados_equilibrio_artigo(T_cond_C, T_evap_C, x_pobre, cc):
    P_baixa_Pa = pressao_saturacao_agua_Pa(T_cond_C)
    P_alta_Pa = pressao_saturacao_agua_Pa(T_evap_C)

    # Os dois x são frações mássicas de LiBr.
    x6 = x_pobre
    x3 = (cc.f - 1.0) / cc.f * x6

    T6_C = temperatura_equilibrio_solucao_C(P_baixa_Pa, x6)
    T3_C = temperatura_equilibrio_solucao_C(P_alta_Pa, x3)
    T7_C = temperatura_equilibrio_solucao_C(P_baixa_Pa, x3)

    h7_J_kg = PropsSI("Hmass", "T", T7_C + 273.15, "P", P_baixa_Pa, "Water")
    h8_J_kg = PropsSI("Hmass", "T", T_cond_C + 273.15, "Q", 0, "Water")
    h10_J_kg = PropsSI("Hmass", "T", T_evap_C + 273.15, "Q", 1, "Water")

    return {
        "P_baixa_Pa": P_baixa_Pa,
        "P_alta_Pa": P_alta_Pa,
        "x6": x6,
        "x3": x3,
        "T8_C": T_cond_C,
        "T10_C": T_evap_C,
        "T6_C": T6_C,
        "T3_C": T3_C,
        "T7_C": T7_C,
        "h7_J_kg": h7_J_kg,
        "h8_J_kg": h8_J_kg,
        "h10_J_kg": h10_J_kg,
    }


@dataclass
class ParTrabalho:
    refrigerante: str
    absorvente: str


def entalpia_solucao_J_kg(T_C, x, par):
    """Pátek–Klomfar (2006), Eq. 4. x é a fração mássica de LiBr."""
    if (par.refrigerante, par.absorvente) != ("Water", "LiBr"):
        raise NotImplementedError("Esta correlação vale para água/LiBr.")

    T_K = T_C + 273.15
    if not (273.0 <= T_K <= 500.0 and 0.0 <= x <= 0.75):
        raise ValueError("Temperatura ou concentração fora da faixa da correlação.")

    M_agua = 0.018015268  # kg/mol
    M_LiBr = 0.08685    # kg/mol
    T_crit = 647.096     # K
    h_crit = 37548.5    # J/mol

    # A correlação usa fração molar z, convertida de x.
    mol_LiBr = x / M_LiBr
    mol_agua = (1.0 - x) / M_agua
    z = mol_LiBr / (mol_LiBr + mol_agua)
    M_solucao = z * M_LiBr + (1.0 - z) * M_agua

    # Expoentes e coeficientes da Tabela 7.
    m = (1, 1, 2, 3, 6, 1, 3, 5, 4, 5,
         5, 6, 6, 1, 2, 2, 2, 5, 6, 7,
         1, 1, 2, 2, 2, 3, 1, 1, 1, 1)
    n = (0, 1, 6, 6, 2, 0, 0, 4, 0, 4,
         5, 5, 6, 0, 3, 5, 7, 0, 3, 1,
         0, 4, 2, 6, 7, 0, 0, 1, 2, 3)
    t = (0, 0, 0, 0, 0, 1, 1, 1, 2, 2,
         2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 5, 5, 5, 5)
    a = (
        2.27431, -7.99511, 3.85239e2, -1.63940e4,
        -4.22562e2, 1.13314e-1, -8.33474, -1.73833e4,
        6.49763, 3.24552e3, -1.34643e4, 3.99322e4,
        -2.58877e5, -1.93046e-3, 2.80616, -4.04479e1,
        1.45342e2, -2.74873, -4.49743e2, -1.21794e1,
        -5.83739e-3, 2.33910e-1, 3.41888e-1, 8.85259,
        -1.78731e1, 7.35179e-2, -1.79430e-4,
        1.84261e-3, -6.24282e-3, 6.84765e-3,
    )

    theta = 1.0 - T_K / T_crit
    a_agua = (-0.437196, 0.303440, -1.29582, -0.176410)
    b_agua = (1/3, 2/3, 5/6, 21/6)
    h_agua_molar = h_crit * (
        1.0 + sum(ai * theta**bi for ai, bi in zip(a_agua, b_agua))
    )

    tau = T_crit / (T_K - 221.0)
    soma = sum(
        ai * z**mi * (0.4 - z)**ni * tau**ti
        for ai, mi, ni, ti in zip(a, m, n, t)
    )

    h_solucao_molar = (1.0 - z) * h_agua_molar + h_crit * soma
    return h_solucao_molar / M_solucao  # J/kg


def estados_com_bombas(est, cc, par):
    P_baixa = est["P_baixa_Pa"]
    P_alta = est["P_alta_Pa"]
    delta_P = P_alta - P_baixa

    # Entalpias nas saídas do absorvedor (3) e do gerador (6).
    h3 = entalpia_solucao_J_kg(est["T3_C"], est["x3"], par)
    h6 = entalpia_solucao_J_kg(est["T6_C"], est["x6"], par)

    # Densidades nas entradas das bombas, como líquidos saturados.
    rho6 = PropsSI(
        "Dmass", "T", est["T6_C"] + 273.15, "Q", 0,
        f"INCOMP::LiBr[{est['x6']}]",
    )
    rho8 = PropsSI("Dmass", "P", P_baixa, "Q", 0, "Water")

    w_sol = delta_P / (rho6 * cc.eta_bomba)
    w_ref = delta_P / (rho8 * cc.eta_bomba)

    h5 = h6 + w_sol
    h9 = est["h8_J_kg"] + w_ref

    # A bomba de solução conserva a concentração x6.
    T5_C = brentq(
        lambda T_C: entalpia_solucao_J_kg(T_C, est["x6"], par) - h5,
        0.0, 200.0,
    )
    T9_C = PropsSI("T", "P", P_alta, "Hmass", h9, "Water") - 273.15

    return {
        **est,
        "h3_J_kg": h3,
        "h6_J_kg": h6,
        "h5_J_kg": h5,
        "h9_J_kg": h9,
        "T5_C": T5_C,
        "T9_C": T9_C,
        "w_bomba_sol_J_kg": w_sol,
        "w_bomba_ref_J_kg": w_ref,
    }


def estados_com_trocador(est, eps_SHX, cc, par):
    T3_C = est["T3_C"]
    T5_C = est["T5_C"]

    if not 0.0 <= eps_SHX < 1.0 or T3_C <= T5_C:
        raise ValueError("Efetividade ou temperaturas de entrada inválidas no SHX.")

    if cc.shx_base_quente:
        T2_C = T3_C - eps_SHX * (T3_C - T5_C)
        h2 = entalpia_solucao_J_kg(T2_C, est["x3"], par)
        q_SHX = cc.f * (est["h3_J_kg"] - h2)
        h4 = est["h5_J_kg"] + q_SHX / (cc.f - 1.0)
        T4_C = brentq(
            lambda T_C: entalpia_solucao_J_kg(T_C, est["x6"], par) - h4,
            T5_C, T3_C,
        )
    else:
        T4_C = T5_C + eps_SHX * (T3_C - T5_C)
        h4 = entalpia_solucao_J_kg(T4_C, est["x6"], par)
        q_SHX = (cc.f - 1.0) * (h4 - est["h5_J_kg"])
        h2 = est["h3_J_kg"] - q_SHX / cc.f
        T2_C = brentq(
            lambda T_C: entalpia_solucao_J_kg(T_C, est["x3"], par) - h2,
            T5_C, T3_C,
        )

    return {
        **est,
        "T2_C": T2_C,
        "h2_J_kg": h2,
        "T4_C": T4_C,
        "h4_J_kg": h4,
        "q_SHX_J_kg_ref": q_SHX,
        "h1_J_kg": h2,  # Válvula 2 -> 1, isoentálpica.
    }



def flash_valvula(est, par):
    """Equilíbrio adiabático do estado 1, com LiBr apenas na fase líquida."""
    pressao = est["P_baixa_Pa"]
    concentracao = est["x3"]
    entalpia = est["h1_J_kg"]

    def equilibrio(fracao_vapor):
        x_liquido = concentracao / (1.0 - fracao_vapor)
        temperatura = temperatura_equilibrio_solucao_C(pressao, x_liquido)
        h_liquido = entalpia_solucao_J_kg(temperatura, x_liquido, par)
        h_vapor = PropsSI("Hmass", "T", temperatura + 273.15, "P", pressao, "Water")
        h_mistura = h_liquido + fracao_vapor * (h_vapor - h_liquido)
        return temperatura, x_liquido, h_mistura

    temperatura, _, h_bolha = equilibrio(0.0)
    if entalpia <= h_bolha:
        temperatura = brentq(
            lambda T: entalpia_solucao_J_kg(T, concentracao, par) - entalpia,
            0.0, temperatura,
        )
        return temperatura, concentracao, 0.0

    fracao_vapor = brentq(
        lambda q: equilibrio(q)[2] - entalpia,
        0.0, 1.0 - concentracao / 0.68,
    )
    temperatura, x_liquido, _ = equilibrio(fracao_vapor)
    return temperatura, x_liquido, fracao_vapor


def vazoes_pelo_absorvedor(est, cc):
    # Calor entregue ao processo por kg de refrigerante.
    q_abs_J_kg_ref = (
        (cc.f - 1.0) * est["h4_J_kg"]
        + est["h10_J_kg"]
        - cc.f * est["h3_J_kg"]
    )

    if q_abs_J_kg_ref <= 0.0:
        raise ValueError("O absorvedor precisa entregar calor ao processo.")

    m_ref_kg_s = cc.Q_abs_W / q_abs_J_kg_ref

    return {
        "q_abs_J_kg_ref": q_abs_J_kg_ref,
        "m_ref_kg_s": m_ref_kg_s,
        "m_rica_kg_s": cc.f * m_ref_kg_s,
        "m_pobre_kg_s": (cc.f - 1.0) * m_ref_kg_s,
    }



def balancos_de_energia(est, vazoes, cc):
    m_ref = vazoes["m_ref_kg_s"]
    m_rica = vazoes["m_rica_kg_s"]
    m_pobre = vazoes["m_pobre_kg_s"]

    Q_gerador_W = (
        m_pobre * est["h6_J_kg"]
        + m_ref * est["h7_J_kg"]
        - m_rica * est["h1_J_kg"]
    )
    Q_evaporador_W = m_ref * (est["h10_J_kg"] - est["h9_J_kg"])
    Q_condensador_W = m_ref * (est["h7_J_kg"] - est["h8_J_kg"])
    Q_SHX_W = m_ref * est["q_SHX_J_kg_ref"]

    if min(Q_gerador_W, Q_evaporador_W, Q_condensador_W) <= 0.0:
        raise ValueError("Gerador, evaporador e condensador precisam de cargas positivas.")

    W_bombas_W = (
        m_pobre * est["w_bomba_sol_J_kg"]
        + m_ref * est["w_bomba_ref_J_kg"]
    )

    Q_fonte_W = Q_gerador_W + Q_evaporador_W
    COP = cc.Q_abs_W / Q_fonte_W
    residuo_W = Q_fonte_W + W_bombas_W - cc.Q_abs_W - Q_condensador_W

    return {
        "Q_gerador_W": Q_gerador_W,
        "Q_evaporador_W": Q_evaporador_W,
        "Q_condensador_W": Q_condensador_W,
        "Q_SHX_W": Q_SHX_W,
        "W_bombas_W": W_bombas_W,
        "Q_fonte_W": Q_fonte_W,
        "COP": COP,
        "residuo_W": residuo_W,
    }



def dmlt_K(delta_T_1_K, delta_T_2_K, trocador):
    """Eq. (6), para duas diferenças terminais positivas."""
    if min(delta_T_1_K, delta_T_2_K) <= 0.0:
        raise ValueError(
            f"{trocador}: diferenças terminais precisam ser positivas. "
            f"Valores: {delta_T_1_K:.2f} K e {delta_T_2_K:.2f} K."
        )
    if isclose(delta_T_1_K, delta_T_2_K, rel_tol=1e-8):
        return (delta_T_1_K + delta_T_2_K) / 2.0

    dt_maior = max(delta_T_1_K, delta_T_2_K)
    dt_menor = min(delta_T_1_K, delta_T_2_K)
    diferenca_K = dt_maior - dt_menor
    return diferenca_K / log1p(diferenca_K / dt_menor)


def avaliar_ciclo(ponto, cc, par):
    """Calcula estados, cargas e diferenças terminais para um ponto de operação."""
    T_cond_C, T_evap_C, x6, eps_SHX = ponto
    if T_evap_C <= T_cond_C:
        raise ValueError("A temperatura de evaporação deve superar a de condensação.")

    est = estados_equilibrio_artigo(T_cond_C, T_evap_C, x6, cc)
    est = estados_com_bombas(est, cc, par)
    est = estados_com_trocador(est, eps_SHX, cc, par)
    vazoes = vazoes_pelo_absorvedor(est, cc)
    potencias = balancos_de_energia(est, vazoes, cc)

    _, T_entre_C = fonte_em_serie(
        potencias["Q_gerador_W"], potencias["Q_evaporador_W"], cc
    )
    primeiro, segundo = cc.ordem_fonte
    T_fonte_C = {
        primeiro: (cc.T_fonte_in_C, T_entre_C),
        segundo: (T_entre_C, cc.T_fonte_out_C),
    }
    T_ger_in_C, T_ger_out_C = T_fonte_C["gerador"]
    T_evap_in_C, T_evap_out_C = T_fonte_C["evaporador"]
    T_eq_abs_pobre_C = temperatura_equilibrio_solucao_C(est["P_alta_Pa"], x6)

    # Absorvedor e gerador usam temperaturas de equilíbrio e pareamento
    # contracorrente. T7 também é o equilíbrio para x3 à pressão baixa.
    diferencas_K = {
        "absorvedor": (
            T_eq_abs_pobre_C - cc.T_processo_out_C,
            est["T3_C"] - cc.T_processo_in_C,
        ),
        "condensador": (
            T_cond_C - cc.T_resfriamento_in_C,
            T_cond_C - cc.T_resfriamento_out_C,
        ),
        "gerador": (
            T_ger_in_C - est["T6_C"],
            T_ger_out_C - est["T7_C"],
        ),
        "evaporador": (
            T_evap_in_C - T_evap_C,
            T_evap_out_C - T_evap_C,
        ),
        "trocador_solucao": (
            est["T3_C"] - est["T4_C"],
            est["T2_C"] - est["T5_C"],
        ),
    }
    cargas_W = {
        "absorvedor": cc.Q_abs_W,
        "condensador": potencias["Q_condensador_W"],
        "gerador": potencias["Q_gerador_W"],
        "evaporador": potencias["Q_evaporador_W"],
        "trocador_solucao": potencias["Q_SHX_W"],
    }
    return {
        "estados": est,
        "vazoes": vazoes,
        "potencias": potencias,
        "T_entre_C": T_entre_C,
        "T_fonte_C": T_fonte_C,
        "T_eq_abs_pobre_C": T_eq_abs_pobre_C,
        "diferencas_K": diferencas_K,
        "cargas_W": cargas_W,
    }


def producao_vapor_kg_s(cc):
    """Vazão de vapor saturado produzido a partir de líquido saturado."""
    if cc.T_processo_in_C != cc.T_processo_out_C:
        raise ValueError("A produção de vapor requer processo isotérmico.")
    T_K = cc.T_processo_out_C + 273.15
    h_liquido = PropsSI("Hmass", "T", T_K, "Q", 0, "Water")
    h_vapor = PropsSI("Hmass", "T", T_K, "Q", 1, "Water")
    return cc.Q_abs_W / (h_vapor - h_liquido)


def dimensionar_areas(cargas_W, diferencas_K, coeficientes_U=U_W_m2K):
    """Eq. (6), com Q em W e U em W/(m² K)."""
    return {
        nome: carga_W / (coeficientes_U[nome] * dmlt_K(*diferencas_K[nome], nome))
        for nome, carga_W in cargas_W.items()
    }


if __name__ == "__main__":
    cc = CondicoesArtigo()
    par = ParTrabalho(refrigerante="Water", absorvente="LiBr")
    ciclo = avaliar_ciclo(PONTO_INICIAL, cc, par)
    areas = dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"])

    print(f"Caso de referência: {cc.Q_abs_W / 1000:.0f} kW úteis")
    print(f"Temperatura intermediária da fonte: {ciclo['T_entre_C']:.2f} °C")
    print(f"COP térmico: {ciclo['potencias']['COP']:.4f}")
    for nome, area in areas.items():
        print(f"{nome:>17s}: {area:.2f} m²")
    print(f"Área física total: {sum(areas.values()):.2f} m²")


