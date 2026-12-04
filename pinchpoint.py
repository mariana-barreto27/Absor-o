from CoolProp.CoolProp import PropsSI
from dataclasses import dataclass
from scipy.optimize import brentq


@dataclass
class CondicoesContorno:
    # Demanda definida para nosso AHT
    Q_abs_W: float = 170_000.0
    T_processo_C: float = 120.0

    # Hipótese inicial: fonte quente isotérmica a 90 °C
    T_fonte_C: float = 100.0

    # Hipótese inicial: rejeição para reservatório a 30 °C
    T_rejeicao_C: float = 30.0


cc = CondicoesContorno()

print(cc)
@dataclass
class ParTrabalho:
    refrigerante: str
    absorvente: str


@dataclass
class ParametrosModelo:
    # Diferenças mínimas de temperatura dos trocadores
    pinch_gerador_K: float = 10.0
    pinch_evaporador_K: float = 10.0
    pinch_absorvedor_K: float = 10.0
    pinch_condensador_K: float = 10.0
    pinch_solucao_K: float = 10.0
    eta_bomba_ref: float = 0.50
    eta_bomba_sol: float = 0.50


# Escolha do par de trabalho
par = ParTrabalho(
    refrigerante="Water",
    absorvente="LiBr",
)

# Parâmetros do modelo
pm = ParametrosModelo()

print(f"Par selecionado: {par.refrigerante}/{par.absorvente}")
print(pm)



def pressao_saturacao_Pa(T_C, par):
    T_K = T_C + 273.15

    return PropsSI(
        "P",
        "T", T_K,
        "Q", 0,
        par.refrigerante,
    )
T_cond_C = cc.T_rejeicao_C + pm.pinch_condensador_K
T_evap_C = cc.T_fonte_C - pm.pinch_evaporador_K

P_baixa_Pa = pressao_saturacao_Pa(T_cond_C, par)
P_alta_Pa = pressao_saturacao_Pa(T_evap_C, par)

print(f"Temperatura de condensacao: {T_cond_C:.1f} °C")
print(f"Temperatura de evaporacao:  {T_evap_C:.1f} °C")

print(f"Pressao baixa: {P_baixa_Pa / 1e5:.5f} bar abs")
print(f"Pressao alta:  {P_alta_Pa / 1e5:.5f} bar abs")

def concentracao_equilibrio(T_C, P_Pa, par):
    if (par.refrigerante, par.absorvente) != ("Water", "LiBr"):
        raise NotImplementedError(
            "As propriedades deste par ainda precisam ser implementadas."
        )

    T_K = T_C + 273.15

    def residuo(x):
        solucao = f"INCOMP::{par.absorvente}[{x}]"

        P_calculada_Pa = PropsSI(
            "P",
            "T", T_K,
            "Q", 0,
            solucao,
        )

        return P_calculada_Pa - P_Pa

    return brentq(residuo, 0.0, 0.75)

T_gerador_C = cc.T_fonte_C - pm.pinch_gerador_K
T_absorvedor_C = cc.T_processo_C + pm.pinch_absorvedor_K

x_pobre = concentracao_equilibrio(
    T_gerador_C, P_baixa_Pa, par
)

x_rica = concentracao_equilibrio(
    T_absorvedor_C, P_alta_Pa, par
)

print(f"LiBr na solucao pobre em agua: {100 * x_pobre:.2f}%")
print(f"LiBr na solucao rica em agua:  {100 * x_rica:.2f}%")

if x_pobre <= x_rica:
    print("Ponto inviavel: a absorcao exige x_pobre > x_rica.")
else:
    f = x_pobre / (x_pobre - x_rica)
    print(f"Condicao de circulacao atendida. f = {f:.2f}")

def razoes_vazao(x_pobre, x_rica):
    if not 0.0 < x_rica < x_pobre < 1.0:
        raise ValueError(
            "As concentracoes devem satisfazer "
            "0 < x_rica < x_pobre < 1."
        )

    diferenca = x_pobre - x_rica

    return {
        "rica_por_ref": x_pobre / diferenca,
        "pobre_por_ref": x_rica / diferenca,
    }

razoes = razoes_vazao(x_pobre, x_rica)

print(
    f"Solucao rica / refrigerante: "
    f"{razoes['rica_por_ref']:.4f}"
)

print(
    f"Solucao pobre / refrigerante: "
    f"{razoes['pobre_por_ref']:.4f}"
)

residuo_massa = (
    razoes["rica_por_ref"]
    - razoes["pobre_por_ref"]
    - 1.0
)

residuo_LiBr = (
    razoes["rica_por_ref"] * x_rica
    - razoes["pobre_por_ref"] * x_pobre
)

print(f"Residuo de massa: {residuo_massa:.2e}")
print(f"Residuo de LiBr:  {residuo_LiBr:.2e}")

def entalpia_refrigerante_TQ(T_C, titulo, par):
    return PropsSI(
        "Hmass",
        "T", T_C + 273.15,
        "Q", titulo,
        par.refrigerante,
    )


def entalpia_refrigerante_TP(T_C, P_Pa, par):
    return PropsSI(
        "Hmass",
        "T", T_C + 273.15,
        "P", P_Pa,
        par.refrigerante,
    )

# Estado 7: vapor que sai do gerador, na pressao baixa
h7_J_kg = entalpia_refrigerante_TP(
    T_gerador_C, P_baixa_Pa, par
)

# Estado 8: liquido saturado que sai do condensador
h8_J_kg = entalpia_refrigerante_TQ(
    T_cond_C, 0, par
)

# Estado 10: vapor saturado que sai do evaporador
h10_J_kg = entalpia_refrigerante_TQ(
    T_evap_C, 1, par
)

# Calor rejeitado no condensador por kg de refrigerante
q_cond_J_kg = h7_J_kg - h8_J_kg

print(f"h7:  {h7_J_kg / 1000:.2f} kJ/kg")
print(f"h8:  {h8_J_kg / 1000:.2f} kJ/kg")
print(f"h10: {h10_J_kg / 1000:.2f} kJ/kg")

print(
    f"Calor especifico rejeitado no condensador: "
    f"{q_cond_J_kg / 1000:.2f} kJ/kg"
)


def entalpia_solucao_J_kg(T_C, x, par):
    if (par.refrigerante, par.absorvente) != ("Water", "LiBr"):
        raise NotImplementedError(
            "Entalpia ainda nao implementada para este par."
        )

    T_K = T_C + 273.15

    if not 273.0 <= T_K <= 500.0:
        raise ValueError("Temperatura fora da faixa 273 a 500 K.")

    if not 0.0 <= x <= 0.75:
        raise ValueError("Fracao massica de LiBr fora de 0 a 0.75.")

    # Constantes da formulacao
    M_agua = 0.018015268  # kg/mol
    M_LiBr = 0.08685     # kg/mol
    T_crit = 647.096     # K
    h_crit_molar = 37548.5  # J/mol

    # Conversao da fracao massica x para a fracao molar z
    z = (
        (x / M_LiBr)
        / (x / M_LiBr + (1.0 - x) / M_agua)
    )

    M_solucao = z * M_LiBr + (1.0 - z) * M_agua

    # Expoentes dos termos da correlacao
    m = (
        1, 1, 2, 3, 6, 1, 3, 5, 4, 5,
        5, 6, 6, 1, 2, 2, 2, 5, 6, 7,
        1, 1, 2, 2, 2, 3, 1, 1, 1, 1,
    )

    n = (
        0, 1, 6, 6, 2, 0, 0, 4, 0, 4,
        5, 5, 6, 0, 3, 5, 7, 0, 3, 1,
        0, 4, 2, 6, 7, 0, 0, 1, 2, 3,
    )

    t = (
        0, 0, 0, 0, 0, 1, 1, 1, 2, 2,
        2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 5, 5, 5, 5,
    )

    # Coeficientes dos 30 termos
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

    # Entalpia molar da agua na formulacao
    a_agua = (
        -4.37196e-1, 3.03440e-1,
        -1.29582, -1.76410e-1,
    )

    b_agua = (
        1.0 / 3.0, 2.0 / 3.0,
        5.0 / 6.0, 21.0 / 6.0,
    )

    theta = 1.0 - T_K / T_crit

    h_agua_molar = h_crit_molar * (
        1.0 + sum(
            ai * theta**bi
            for ai, bi in zip(a_agua, b_agua)
        )
    )

    # Contribuicao da solucao
    tau = T_crit / (T_K - 221.0)

    soma = sum(
        ai * z**mi * (0.4 - z)**ni * tau**ti
        for ai, mi, ni, ti in zip(a, m, n, t)
    )

    h_solucao_molar = (
        (1.0 - z) * h_agua_molar
        + h_crit_molar * soma
    )

    # Conversao de J/mol para J/kg
    return h_solucao_molar / M_solucao


# Ponto 2: solucao pobre em agua, saindo do gerador
h2_J_kg = entalpia_solucao_J_kg(
    T_gerador_C, x_pobre, par
)

# Ponto 5: solucao rica em agua, saindo do absorvedor
h5_J_kg = entalpia_solucao_J_kg(
    T_absorvedor_C, x_rica, par
)

print(f"h2: {h2_J_kg / 1000:.2f} kJ/kg")
print(f"h5: {h5_J_kg / 1000:.2f} kJ/kg")


def trabalho_bomba_J_kg(
    P_entrada_Pa,
    P_saida_Pa,
    rho_kg_m3,
    eta,
):
    if not 0.0 < eta <= 1.0:
        raise ValueError("A eficiencia deve estar entre 0 e 1.")

    delta_P_Pa = P_saida_Pa - P_entrada_Pa

    return delta_P_Pa / (rho_kg_m3 * eta)


# Densidade do liquido saturado no ponto 8
rho8_kg_m3 = PropsSI(
    "Dmass",
    "T", T_cond_C + 273.15,
    "Q", 0,
    par.refrigerante,
)

# Trabalho especifico da bomba: ponto 8 -> ponto 9
w_bomba_ref_J_kg = trabalho_bomba_J_kg(
    P_baixa_Pa,
    P_alta_Pa,
    rho8_kg_m3,
    pm.eta_bomba_ref,
)

# Entalpia na saida da bomba
h9_J_kg = h8_J_kg + w_bomba_ref_J_kg

# Temperatura na saida da bomba
T9_C = PropsSI(
    "T",
    "P", P_alta_Pa,
    "Hmass", h9_J_kg,
    par.refrigerante,
) - 273.15

# Calor recebido no evaporador: ponto 9 -> ponto 10
q_evap_J_kg = h10_J_kg - h9_J_kg

print(f"Trabalho da bomba: {w_bomba_ref_J_kg:.2f} J/kg")
print(f"h9: {h9_J_kg / 1000:.2f} kJ/kg")
print(f"T9: {T9_C:.3f} °C")
print(f"Calor recebido no evaporador: {q_evap_J_kg / 1000:.2f} kJ/kg")

def densidade_solucao_kg_m3(T_C, P_Pa, x, par):
    if (par.refrigerante, par.absorvente) != ("Water", "LiBr"):
        raise NotImplementedError(
            "Densidade ainda nao implementada para este par."
        )

    solucao = f"INCOMP::{par.absorvente}[{x}]"

    return PropsSI(
        "Dmass",
        "T", T_C + 273.15,
        "P", P_Pa,
        solucao,
    )

# Ponto 2: densidade da solucao pobre na saida do gerador
rho2_kg_m3 = densidade_solucao_kg_m3(
    T_gerador_C,
    P_baixa_Pa,
    x_pobre,
    par,
)

# Trabalho por kg de solucao pobre: ponto 2 -> ponto 3
w_bomba_sol_J_kg = trabalho_bomba_J_kg(
    P_baixa_Pa,
    P_alta_Pa,
    rho2_kg_m3,
    pm.eta_bomba_sol,
)

# Ponto 3: entalpia depois da bomba da solucao
h3_J_kg = h2_J_kg + w_bomba_sol_J_kg

print(f"Densidade no ponto 2: {rho2_kg_m3:.2f} kg/m³")
print(
    f"Trabalho da bomba da solucao: "
    f"{w_bomba_sol_J_kg:.2f} J/kg de solucao pobre"
)
print(f"h3: {h3_J_kg / 1000:.2f} kJ/kg")

w_bombas_por_ref_J_kg = (
    w_bomba_ref_J_kg
    + razoes["pobre_por_ref"] * w_bomba_sol_J_kg
)

print(
    f"Trabalho total das bombas por kg de refrigerante: "
    f"{w_bombas_por_ref_J_kg:.2f} J/kg"
)

def temperatura_solucao_C(h_J_kg, x, par):
    def residuo(T_C):
        return entalpia_solucao_J_kg(T_C, x, par) - h_J_kg

    return brentq(
        residuo,
        273.0 - 273.15,
        500.0 - 273.15,
    )

# Temperaturas de entrada do trocador
T3_C = temperatura_solucao_C(h3_J_kg, x_pobre, par)
T5_C = T_absorvedor_C

# Razoes entre vazoes de solucao e refrigerante
r_pobre = razoes["pobre_por_ref"]
r_rica = razoes["rica_por_ref"]

pinch_K = pm.pinch_solucao_K

if T5_C - T3_C <= pinch_K:
    raise ValueError(
        "Nao ha diferenca de temperatura para recuperar "
        "calor com esse pinch."
    )

# Limite da corrente fria: T4 nao pode ultrapassar T5 - pinch
h4_limite_J_kg = entalpia_solucao_J_kg(
    T5_C - pinch_K, x_pobre, par
)

# Limite da corrente quente: T6 nao pode ficar abaixo de T3 + pinch
h6_limite_J_kg = entalpia_solucao_J_kg(
    T3_C + pinch_K, x_rica, par
)

# Limites de calor transferido por kg de refrigerante
q_limite_frio_J_kg_ref = (
    r_pobre * (h4_limite_J_kg - h3_J_kg)
)

q_limite_quente_J_kg_ref = (
    r_rica * (h5_J_kg - h6_limite_J_kg)
)

q_solucao_J_kg_ref = min(
    q_limite_frio_J_kg_ref,
    q_limite_quente_J_kg_ref,
)

# Entalpias reais de saida, pelo balanco de energia
h4_J_kg = h3_J_kg + q_solucao_J_kg_ref / r_pobre
h6_J_kg = h5_J_kg - q_solucao_J_kg_ref / r_rica

# Temperaturas correspondentes
T4_C = temperatura_solucao_C(h4_J_kg, x_pobre, par)
T6_C = temperatura_solucao_C(h6_J_kg, x_rica, par)

diferencas_K = []

for i in range(51):
    fracao = i / 50

    h_frio = h3_J_kg + fracao * (h4_J_kg - h3_J_kg)
    h_quente = h6_J_kg + fracao * (h5_J_kg - h6_J_kg)

    T_frio = temperatura_solucao_C(h_frio, x_pobre, par)
    T_quente = temperatura_solucao_C(h_quente, x_rica, par)

    diferencas_K.append(T_quente - T_frio)

pinch_verificado_K = min(diferencas_K)

if pinch_verificado_K < pinch_K - 1e-5:
    raise ValueError(
        "Pinch interno menor que o definido: "
        "e necessario reduzir a troca de calor."
    )

print(f"T3: {T3_C:.3f} °C")
print(f"T4: {T4_C:.3f} °C")
print(f"T6: {T6_C:.3f} °C")

print(f"h4: {h4_J_kg / 1000:.2f} kJ/kg de solucao pobre")
print(f"h6: {h6_J_kg / 1000:.2f} kJ/kg de solucao rica")

print(
    f"Calor recuperado: "
    f"{q_solucao_J_kg_ref / 1000:.2f} kJ/kg de refrigerante"
)

print(f"DT extremidade quente: {T5_C - T4_C:.3f} K")
print(f"DT extremidade fria: {T6_C - T3_C:.3f} K")
print(f"Menor DT nas secoes verificadas: {pinch_verificado_K:.3f} K")

# Ponto 1: corrente depois da valvula, entrando no gerador
h1_J_kg = h6_J_kg

print(f"h1: {h1_J_kg / 1000:.2f} kJ/kg")


# Calor entregue no absorvedor por kg de refrigerante
q_abs_J_kg_ref = (
    razoes["pobre_por_ref"] * h4_J_kg
    + h10_J_kg
    - razoes["rica_por_ref"] * h5_J_kg
)

if q_abs_J_kg_ref <= 0:
    raise ValueError(
        "O ponto calculado nao entrega calor no absorvedor."
    )

# Vazao de refrigerante necessaria para atender a demanda
m_dot_ref_kg_s = cc.Q_abs_W / q_abs_J_kg_ref

# Vazoes de solucao correspondentes
m_dot_pobre_kg_s = (
    razoes["pobre_por_ref"] * m_dot_ref_kg_s
)

m_dot_rica_kg_s = (
    razoes["rica_por_ref"] * m_dot_ref_kg_s
)

# Conferencia do balanco do absorvedor com as vazoes reais
Q_abs_calculado_W = (
    m_dot_pobre_kg_s * h4_J_kg
    + m_dot_ref_kg_s * h10_J_kg
    - m_dot_rica_kg_s * h5_J_kg
)

print(
    f"Calor entregue por kg de refrigerante: "
    f"{q_abs_J_kg_ref / 1000:.2f} kJ/kg"
)

print(f"Vazao de refrigerante: {m_dot_ref_kg_s:.6f} kg/s")
print(f"Vazao de solucao pobre: {m_dot_pobre_kg_s:.6f} kg/s")
print(f"Vazao de solucao rica: {m_dot_rica_kg_s:.6f} kg/s")

print(
    f"Calor util calculado: "
    f"{Q_abs_calculado_W / 1000:.3f} kW"
)

# Gerador: calor recebido da fonte
Q_gerador_W = (
    m_dot_pobre_kg_s * h2_J_kg
    + m_dot_ref_kg_s * h7_J_kg
    - m_dot_rica_kg_s * h1_J_kg
)

# Evaporador: calor recebido da fonte
Q_evaporador_W = (
    m_dot_ref_kg_s * (h10_J_kg - h9_J_kg)
)

# Condensador: calor rejeitado
Q_condensador_W = (
    m_dot_ref_kg_s * (h7_J_kg - h8_J_kg)
)

# A mesma fonte alimenta o gerador e o evaporador
Q_fonte_W = Q_gerador_W + Q_evaporador_W

if (
    Q_gerador_W <= 0
    or Q_evaporador_W <= 0
    or Q_condensador_W <= 0
):
    raise ValueError(
        "Algum equipamento apresentou calor com sinal "
        "contrario ao esperado para este AHT."
    )


# Bomba de refrigerante: 8 -> 9
W_bomba_ref_W = (
    m_dot_ref_kg_s * w_bomba_ref_J_kg
)

# Bomba de solucao: 2 -> 3
W_bomba_sol_W = (
    m_dot_pobre_kg_s * w_bomba_sol_J_kg
)

W_bombas_W = W_bomba_ref_W + W_bomba_sol_W


COP_termico = Q_abs_calculado_W / Q_fonte_W

COP_com_bombas = (
    Q_abs_calculado_W
    / (Q_fonte_W + W_bombas_W)
)

residuo_energia_W = (
    Q_fonte_W
    + W_bombas_W
    - Q_abs_calculado_W
    - Q_condensador_W
)

print(f"Calor recebido no gerador: {Q_gerador_W / 1000:.3f} kW")
print(f"Calor recebido no evaporador: {Q_evaporador_W / 1000:.3f} kW")
print(f"Calor total recebido da fonte: {Q_fonte_W / 1000:.3f} kW")

print(f"Calor util do absorvedor: {Q_abs_calculado_W / 1000:.3f} kW")
print(f"Calor rejeitado no condensador: {Q_condensador_W / 1000:.3f} kW")

print(f"Potencia da bomba de refrigerante: {W_bomba_ref_W:.3f} W")
print(f"Potencia da bomba de solucao: {W_bomba_sol_W:.3f} W")
print(f"Potencia total das bombas: {W_bombas_W:.3f} W")

print(f"COP termico: {COP_termico:.5f}")
print(f"COP incluindo bombas: {COP_com_bombas:.5f}")
print(f"erro: {residuo_energia_W:.3e} W")