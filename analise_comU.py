from dataclasses import dataclass
from CoolProp.CoolProp import PropsSI
from scipy.optimize import brentq
from math import isclose, log1p
from math import log, sqrt
from scipy.optimize import least_squares, minimize

@dataclass
class CondicoesArtigo:
    Q_abs_W: float = 120_000.0

    T_processo_in_C: float = 110.0
    T_processo_out_C: float = 120.0

    T_fonte_in_C: float = 90.0
    T_fonte_out_C: float = 80.0

    T_resfriamento_in_C: float = 20.0
    T_resfriamento_out_C: float = 30.0

    f: float = 15.0
    eta_bomba: float = 0.50       # Ambas as bombas
    peso_area_SHX: float = 0.50   # Peso do trocador de solução na Eq. (15)


cc = CondicoesArtigo()

# Coeficientes da seção 2.2, em W/(m² K)
U_W_m2K = {
    "absorvedor": 1000.0,
    "gerador": 1500.0,
    "evaporador": 1500.0,
    "condensador": 3700.0,
    "trocador_solucao": 1300.0,
}

r_rica = cc.f
r_pobre = cc.f - 1.0

# Eq. (4): produto da vazão mássica pelo calor específico
C_processo_W_K = cc.Q_abs_W / (
    cc.T_processo_out_C - cc.T_processo_in_C
)


def fonte_em_serie(Q_gerador_W, Q_evaporador_W, cc):
    """Calcula m_dot*cp da fonte e a temperatura entre os equipamentos."""
    Q_fonte_W = Q_gerador_W + Q_evaporador_W
    C_fonte_W_K = Q_fonte_W / (cc.T_fonte_in_C - cc.T_fonte_out_C)
    T_entre_C = cc.T_fonte_in_C - Q_gerador_W / C_fonte_W_K

    return C_fonte_W_K, T_entre_C


print(f"Rica / refrigerante: {r_rica:.1f}")
print(f"Pobre / refrigerante: {r_pobre:.1f}")
print(f"m_dot * cp do processo: {C_processo_W_K / 1000:.2f} kW/K")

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
        "T6_C": T6_C,
        "T3_C": T3_C,
        "T7_C": T7_C,
        "h7_J_kg": h7_J_kg,
        "h8_J_kg": h8_J_kg,
        "h10_J_kg": h10_J_kg,
    }


# Valores de tentativa: T_cond, T_evap e fração mássica de LiBr em 6.
est = estados_equilibrio_artigo(32.5, 73.0, 0.63, cc)

print(f"P baixa: {est['P_baixa_Pa'] / 1e5:.5f} bar abs")
print(f"P alta:  {est['P_alta_Pa'] / 1e5:.5f} bar abs")
print(f"LiBr no ponto 6: {100 * est['x6']:.2f}% em massa")
print(f"LiBr no ponto 3: {100 * est['x3']:.2f}% em massa")
print(f"T6, solução na saída do gerador: {est['T6_C']:.2f} °C")
print(f"T3, solução na saída do absorvedor: {est['T3_C']:.2f} °C")
print(f"T7, vapor na saída do gerador: {est['T7_C']:.2f} °C")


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


par = ParTrabalho(refrigerante="Water", absorvente="LiBr")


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


est = estados_com_bombas(est, cc, par)

for i in (3, 6, 5, 9):
    print(f"h{i}: {est[f'h{i}_J_kg'] / 1000:.3f} kJ/kg")

print(f"T5: {est['T5_C']:.3f} °C")
print(f"T9: {est['T9_C']:.3f} °C")
print(f"Bomba de solução: {est['w_bomba_sol_J_kg']:.2f} J/kg de solução")
print(f"Bomba de refrigerante: {est['w_bomba_ref_J_kg']:.2f} J/kg de água")
def estados_com_trocador(est, eps_SHX, cc, par):
    T3_C = est["T3_C"]
    T5_C = est["T5_C"]

    if not 0.0 <= eps_SHX < 1.0 or T3_C <= T5_C:
        raise ValueError("Efetividade ou temperaturas de entrada inválidas no SHX.")

    # 3 -> 2: resfriamento da solução rica em água, pela Eq. (5).
    T2_C = T3_C - eps_SHX * (T3_C - T5_C)
    h2 = entalpia_solucao_J_kg(T2_C, est["x3"], par)

    # Calor trocado por kg de refrigerante.
    q_SHX = cc.f * (est["h3_J_kg"] - h2)

    # 5 -> 4: aquecimento da solução pobre em água.
    h4 = est["h5_J_kg"] + q_SHX / (cc.f - 1.0)
    if h4 >= entalpia_solucao_J_kg(T3_C, est["x6"], par):
        raise ValueError("A temperatura do ponto 4 alcançaria ou superaria T3.")

    T4_C = T5_C
    if h4 > entalpia_solucao_J_kg(T5_C, est["x6"], par):
        T4_C = brentq(
            lambda T_C: entalpia_solucao_J_kg(T_C, est["x6"], par) - h4,
            T5_C,
            T3_C,
        )

    return {
        **est,
        "T2_C": T2_C,
        "h2_J_kg": h2,
        "T4_C": T4_C,
        "h4_J_kg": h4,
        "q_SHX_J_kg_ref": q_SHX,
        "h1_J_kg": h2,  # 2 -> 1: válvula isoentálpica.
    }


eps_SHX = 0.65  # Valor de teste.
est = estados_com_trocador(est, eps_SHX, cc, par)

print(f"T2: {est['T2_C']:.2f} °C")
print(f"T4: {est['T4_C']:.2f} °C")
print(f"h2 = h1: {est['h2_J_kg'] / 1000:.2f} kJ/kg de solução rica")
print(f"h4: {est['h4_J_kg'] / 1000:.2f} kJ/kg de solução pobre")
print(f"q_SHX: {est['q_SHX_J_kg_ref'] / 1000:.2f} kJ/kg de refrigerante")
print(f"T3 - T4: {est['T3_C'] - est['T4_C']:.2f} K")
print(f"T2 - T5: {est['T2_C'] - est['T5_C']:.2f} K")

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


vazoes = vazoes_pelo_absorvedor(est, cc)

print(f"Calor específico no absorvedor: {vazoes['q_abs_J_kg_ref'] / 1000:.2f} kJ/kg de refrigerante")
print(f"Vazão de refrigerante (10): {vazoes['m_ref_kg_s']:.5f} kg/s")
print(f"Vazão de solução pobre em água (4): {vazoes['m_pobre_kg_s']:.5f} kg/s")
print(f"Vazão de solução rica em água (3): {vazoes['m_rica_kg_s']:.5f} kg/s")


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


potencias = balancos_de_energia(est, vazoes, cc)

print(f"Calor recebido no gerador: {potencias['Q_gerador_W'] / 1000:.2f} kW")
print(f"Calor recebido no evaporador: {potencias['Q_evaporador_W'] / 1000:.2f} kW")
print(f"Calor rejeitado no condensador: {potencias['Q_condensador_W'] / 1000:.2f} kW")
print(f"Calor recuperado no SHX: {potencias['Q_SHX_W'] / 1000:.2f} kW")
print(f"Potência total das bombas: {potencias['W_bombas_W']:.2f} W")
print(f"Calor total retirado da fonte: {potencias['Q_fonte_W'] / 1000:.2f} kW")
print(f"COP térmico: {potencias['COP']:.4f}")
print(f"Resíduo do balanço global: {potencias['residuo_W']:.2e} W")




##Função para calcular a diferença de temperatura logarítmica média (DMLT)
def dmlt_K(delta_T_1_K, delta_T_2_K, trocador):
    if min(delta_T_1_K, delta_T_2_K) <= 0.0:
        raise ValueError(
            f"{trocador}: diferenças terminais precisam ser positivas. "
            f"Valores: {delta_T_1_K:.2f} K e {delta_T_2_K:.2f} K."
        )

    if isclose(delta_T_1_K, delta_T_2_K, rel_tol=1e-8):
        return (delta_T_1_K + delta_T_2_K) / 2.0

    diferenca_K = delta_T_1_K - delta_T_2_K
    return diferenca_K / log1p(diferenca_K / delta_T_2_K)


# Fonte quente: 13 -> gerador -> 14 = 15 -> evaporador -> 16.
Q_gerador_W = potencias["Q_gerador_W"]
Q_evap_W = potencias["Q_evaporador_W"]
_, T_entre_C = fonte_em_serie(Q_gerador_W, Q_evap_W, cc)

# Condensador: refrigerante 7 -> 8, água de resfriamento 17 -> 18.
T_cond_C = PropsSI("T", "P", est["P_baixa_Pa"], "Q", 0, "Water") - 273.15
delta_T_cond_1_K = T_cond_C - cc.T_resfriamento_in_C
delta_T_cond_2_K = T_cond_C - cc.T_resfriamento_out_C
dmlt_cond_K = dmlt_K(delta_T_cond_1_K, delta_T_cond_2_K, "Condensador")
A_cond_m2 = potencias["Q_condensador_W"] / (
    U_W_m2K["condensador"] * dmlt_cond_K
)

# Evaporador: refrigerante 9 -> 10, fonte quente 15 -> 16.
T_evap_C = PropsSI("T", "P", est["P_alta_Pa"], "Q", 1, "Water") - 273.15
delta_T_evap_1_K = T_entre_C - T_evap_C
delta_T_evap_2_K = cc.T_fonte_out_C - T_evap_C
dmlt_evap_K = dmlt_K(delta_T_evap_1_K, delta_T_evap_2_K, "Evaporador")
A_evap_m2 = Q_evap_W / (U_W_m2K["evaporador"] * dmlt_evap_K)

# Absorvedor: solução 4 -> 3, processo 11 -> 12 em contracorrente.
# Na extremidade do ponto 4, usamos o equilíbrio da solução com x6.
T_eq_abs_pobre_C = temperatura_equilibrio_solucao_C(est["P_alta_Pa"], est["x6"])
delta_T_abs_1_K = T_eq_abs_pobre_C - cc.T_processo_out_C
delta_T_abs_2_K = est["T3_C"] - cc.T_processo_in_C
dmlt_abs_K = dmlt_K(delta_T_abs_1_K, delta_T_abs_2_K, "Absorvedor")
A_abs_m2 = cc.Q_abs_W / (U_W_m2K["absorvedor"] * dmlt_abs_K)

# SHX: solução rica em água 3 -> 2, solução pobre em água 5 -> 4.
delta_T_shx_1_K = est["T3_C"] - est["T4_C"]
delta_T_shx_2_K = est["T2_C"] - est["T5_C"]
dmlt_shx_K = dmlt_K(delta_T_shx_1_K, delta_T_shx_2_K, "SHX")
A_shx_m2 = potencias["Q_SHX_W"] / (U_W_m2K["trocador_solucao"] * dmlt_shx_K)

# Gerador: solução 1 -> 6, fonte quente 13 -> 14 em contracorrente.
# T7_C já foi calculada como temperatura de equilíbrio a P_baixa e x3.
delta_T_ger_1_K = cc.T_fonte_in_C - est["T6_C"]
delta_T_ger_2_K = T_entre_C - est["T7_C"]
dmlt_ger_K = dmlt_K(delta_T_ger_1_K, delta_T_ger_2_K, "Gerador")
A_ger_m2 = Q_gerador_W / (U_W_m2K["gerador"] * dmlt_ger_K)

A_principais_m2 = A_cond_m2 + A_evap_m2 + A_abs_m2 + A_ger_m2

print(f"Temperatura entre gerador e evaporador: {T_entre_C:.2f} °C")
for nome, dmlt, area in (
    ("Condensador", dmlt_cond_K, A_cond_m2),
    ("Evaporador", dmlt_evap_K, A_evap_m2),
    ("Absorvedor", dmlt_abs_K, A_abs_m2),
    ("SHX", dmlt_shx_K, A_shx_m2),
    ("Gerador", dmlt_ger_K, A_ger_m2),
):
    print(f"{nome}: DMLT = {dmlt:.2f} K | Área = {area:.2f} m²")

print(f"Área dos quatro trocadores principais: {A_principais_m2:.2f} m²")
print(f"Área total incluindo o SHX: {A_principais_m2 + A_shx_m2:.2f} m²")


## Parte da análise de otimização do artigo




principais = ("absorvedor", "condensador", "gerador", "evaporador")
shx = "trocador_solucao"
pares_sqr = (
    ("evaporador", "absorvedor"),
    ("absorvedor", "gerador"),
    ("gerador", "condensador"),
)

Q_util_kW = cc.Q_abs_W / 1000
margem_K = 0.01

# Ordem: T_cond em °C, T_evap em °C, LiBr em % no ponto 6, efetividade do SHX.
ponto_inicial = (32.5, 73.0, 63.0, 0.65)

T_min_C = cc.T_resfriamento_out_C + margem_K
T_max_C = cc.T_fonte_out_C - margem_K
limites = (
    (T_min_C, T_max_C),
    (T_min_C, T_max_C),
    (40.0, 68.0),
    (0.05, 0.95),
)


def avaliar_ponto(ponto):
    T_cond_C, T_evap_C, x6_percentual, eps_SHX = ponto
    if T_evap_C <= T_cond_C:
        raise ValueError("A temperatura de evaporação deve superar a de condensação.")

    estados = estados_equilibrio_artigo(
        T_cond_C, T_evap_C, x6_percentual / 100, cc
    )
    estados = estados_com_bombas(estados, cc, par)
    estados = estados_com_trocador(estados, eps_SHX, cc, par)
    fluxos = vazoes_pelo_absorvedor(estados, cc)
    Q = balancos_de_energia(estados, fluxos, cc)

    _, T_entre_C = fonte_em_serie(Q["Q_gerador_W"], Q["Q_evaporador_W"], cc)
    T_eq_abs_C = temperatura_equilibrio_solucao_C(
        estados["P_alta_Pa"], estados["x6"]
    )

    diferencas = {
        "absorvedor": (
            T_eq_abs_C - cc.T_processo_out_C,
            estados["T3_C"] - cc.T_processo_in_C,
        ),
        "condensador": (
            T_cond_C - cc.T_resfriamento_in_C,
            T_cond_C - cc.T_resfriamento_out_C,
        ),
        "gerador": (
            cc.T_fonte_in_C - estados["T6_C"],
            T_entre_C - estados["T7_C"],
        ),
        "evaporador": (T_entre_C - T_evap_C, cc.T_fonte_out_C - T_evap_C),
        shx: (estados["T3_C"] - estados["T4_C"], estados["T2_C"] - estados["T5_C"]),
    }
    cargas_W = {
        "absorvedor": cc.Q_abs_W,
        "condensador": Q["Q_condensador_W"],
        "gerador": Q["Q_gerador_W"],
        "evaporador": Q["Q_evaporador_W"],
        shx: Q["Q_SHX_W"],
    }

    menor_delta_T = min(min(d) for d in diferencas.values())
    if min(cargas_W.values()) <= 0 or menor_delta_T < margem_K:
        raise ValueError("Ponto inviável pelas cargas térmicas ou diferenças terminais.")

    dmlt = {nome: dmlt_K(*d, nome) for nome, d in diferencas.items()}
    areas = {
        nome: cargas_W[nome] / (U_W_m2K[nome] * dmlt[nome])
        for nome in cargas_W
    }

    # Temperaturas internas médias para o fator R do SQR.
    T_abs_media_C = (T_eq_abs_C + estados["T3_C"]) / 2
    T_ger_media_C = (estados["T6_C"] + estados["T7_C"]) / 2
    R_solucao = (T_evap_C - T_cond_C) / (T_abs_media_C - T_ger_media_C)

    return areas, Q["COP"], cargas_W, diferencas, dmlt, R_solucao


# 1. MIN/MAX do artigo, resolvido com SLSQP no Python.
def objetivo_numerico(ponto):
    try:
        areas, *_ = avaliar_ponto(ponto)
    except ValueError:
        return 1e6  # Penalidade para tentativas inviáveis.

    area_principal = sum(areas[nome] for nome in principais)
    return (area_principal + cc.peso_area_SHX * areas[shx]) / Q_util_kW


numerico = minimize(
    objetivo_numerico,
    ponto_inicial,
    method="SLSQP",
    jac="3-point",
    bounds=limites,
    options={"ftol": 1e-11, "maxiter": 150},
)
if not numerico.success or numerico.fun >= 1e6:
    raise RuntimeError(f"MIN/MAX: {numerico.message}")


# 2. SQR com a efetividade do SHX obtida no método numérico.
eps_fixa = numerico.x[3]


def residuos_sqr(variaveis):
    ponto = (*variaveis, eps_fixa)
    try:
        areas, _, cargas_W, diferencas, dmlt, R_solucao = avaliar_ponto(ponto)
    except ValueError:
        return [1e3, 1e3, 1e3]

    pesos = {}
    for nome in principais:
        eta = cargas_W[nome] / cc.Q_abs_W
        z = dmlt[nome] / (sum(diferencas[nome]) / 2)
        R = R_solucao if nome in ("absorvedor", "gerador") else 1.0
        pesos[nome] = sqrt(eta * R / (U_W_m2K[nome] * z))

    # Resíduo zero significa que a razão calculada bate com a razão SQR.
    return [
        log(areas[i] / areas[j]) - log(pesos[i] / pesos[j])
        for i, j in pares_sqr
    ]


inferiores, superiores = zip(*limites[:3])
sqr = least_squares(
    residuos_sqr,
    numerico.x[:3],
    bounds=(inferiores, superiores),
    ftol=1e-12,
    xtol=1e-12,
    gtol=1e-12,
)
if not sqr.success or max(abs(r) for r in sqr.fun) > 1e-7:
    raise RuntimeError(f"SQR: as três relações de área não fecharam. {sqr.message}")


# Comparação dos três casos.
for metodo, ponto in (
    ("Ponto inicial", ponto_inicial),
    ("MIN/MAX (Python)", numerico.x),
    ("SQR", (*sqr.x, eps_fixa)),
):
    T_cond_C, T_evap_C, x6_percentual, eps_SHX = ponto
    areas, COP, *_ = avaliar_ponto(ponto)
    area_principal = sum(areas[nome] for nome in principais)
    area_total = sum(areas.values())

    print(f"\n{metodo}")
    print(f"T_cond = {T_cond_C:.2f} °C | T_evap = {T_evap_C:.2f} °C")
    print(f"LiBr em 6 = {x6_percentual:.2f}% | efetividade SHX = {eps_SHX:.4f}")
    for nome, area in areas.items():
        print(f"  {nome}: {area:.2f} m² ({100 * area / area_total:.2f}%)")
    print(f"Área dos quatro principais: {area_principal:.2f} m²")
    print(f"Área física total: {area_total:.2f} m²")
    print(f"Área específica (Eq. 9): {area_principal / Q_util_kW:.5f} m²/kW")
    print(f"COP térmico: {COP:.5f}")

#rodar agr substituindo o valor de entreada da donte  quente

from dataclasses import replace

cc_base = cc
cc = replace(cc_base, T_fonte_in_C=80.0, T_fonte_out_C=70.0)

try:
    T_min_80 = cc.T_resfriamento_out_C + margem_K
    T_max_80 = cc.T_fonte_out_C - margem_K
    limites_80 = (
        (T_min_80, T_max_80),
        (T_min_80, T_max_80),
        *limites[2:],
    )

    # T_cond, T_evap, concentração de LiBr em % e efetividade do SHX.
    ponto_inicial_80 = (30.5, 68.5, 62.0, 0.70)

    numerico_80 = minimize(
        objetivo_numerico,
        ponto_inicial_80,
        method="SLSQP",
        jac="3-point",
        bounds=limites_80,
        options={"ftol": 1e-11, "maxiter": 150},
    )

    if not numerico_80.success or numerico_80.fun >= 1e6:
        raise RuntimeError(f"Fonte a 80 °C: {numerico_80.message}")

    areas_80, COP_80, *_ = avaliar_ponto(numerico_80.x)
finally:
    cc = cc_base  # Restaura o cenário de 90 °C.

A_principais_80 = sum(areas_80[nome] for nome in principais)

print("\nFonte quente de 80 a 70 °C")
print("T_cond, T_evap, LiBr em %, efetividade SHX:", numerico_80.x)
print(f"Área dos quatro principais: {A_principais_80:.2f} m²")
print(f"Área específica: {A_principais_80 / Q_util_kW:.5f} m²/kW")
print(f"COP: {COP_80:.5f}")


