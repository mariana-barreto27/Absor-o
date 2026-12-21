"""Modelos subcríticos ORC e HTHP com propriedades CoolProp."""

from dataclasses import dataclass, replace

from CoolProp.CoolProp import PropsSI
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class ParametrosCiclos:
    fluido: str = "R1233zd(E)"
    fluido_inferior: str = "R1234yf"
    eta_gerador_eletrico: float = 0.98
    approach_K: float = 3.0
    eta_turbina: float = 0.65
    eta_bomba: float = 0.50
    eta_compressor: float = 0.78
    superaquecimento_K: float = 5.0
    subresfriamento_K: float = 5.0
    eps_IHX: float = 0.25

    def __post_init__(self):
        if any(not 0 < eta <= 1 for eta in (self.eta_turbina, self.eta_bomba, self.eta_compressor, self.eta_gerador_eletrico)):
            raise ValueError("As eficiências isentrópicas devem estar em (0, 1].")
        if not 0 <= self.eps_IHX < 1 or self.approach_K <= 0:
            raise ValueError("A efetividade do IHX e o approach são inválidos.")
        if min(self.superaquecimento_K, self.subresfriamento_K) < 0:
            raise ValueError("Superaquecimento e sub-resfriamento devem ser não negativos.")


def propriedade(fluido, saida, entrada1, valor1, entrada2, valor2):
    return PropsSI(saida, entrada1, valor1, entrada2, valor2, fluido)


def modelo_orc(fonte_in_C, fonte_out_C, resf_in_C, resf_out_C, par=ParametrosCiclos()):
    fluido = par.fluido
    if not resf_in_C <= resf_out_C < fonte_out_C <= fonte_in_C:
        raise ValueError("As temperaturas externas do ORC não são admissíveis.")
    T_evap = fonte_out_C - par.approach_K + 273.15
    T_cond = resf_out_C + par.approach_K + 273.15
    if T_evap <= T_cond:
        raise ValueError("O ORC precisa de pressão crescente entre condensador e evaporador.")

    p_baixa = propriedade(fluido, "P", "T", T_cond, "Q", 0)
    p_alta = propriedade(fluido, "P", "T", T_evap, "Q", 1)
    h1 = propriedade(fluido, "Hmass", "P", p_baixa, "Q", 0)
    s1 = propriedade(fluido, "Smass", "P", p_baixa, "Q", 0)
    h2s = propriedade(fluido, "Hmass", "P", p_alta, "Smass", s1)
    h2 = h1 + (h2s - h1) / par.eta_bomba
    h3 = propriedade(fluido, "Hmass", "P", p_alta, "Q", 1)
    s3 = propriedade(fluido, "Smass", "P", p_alta, "Q", 1)
    h4s = propriedade(fluido, "Hmass", "P", p_baixa, "Smass", s3)
    h4 = h3 - par.eta_turbina * (h3 - h4s)
    q_in, q_out = h3 - h2, h4 - h1
    w = (h3 - h4) - (h2 - h1)
    if min(q_in, q_out, w) <= 0:
        raise ValueError("O ORC precisa produzir trabalho líquido e rejeitar calor.")
    carnot = 1.0 - (resf_in_C + 273.15) / (fonte_in_C + 273.15)
    return dict(eta=w / q_in, carnot=carnot, eta_II=w / q_in / carnot,
                q_in_J_kg=q_in, q_out_J_kg=q_out, w_J_kg=w,
                p_Pa=(p_baixa, p_alta, p_alta, p_baixa), h_J_kg=(h1, h2, h3, h4))


def modelo_hthp(fonte_in_C, fonte_out_C, processo_C, par=ParametrosCiclos()):
    fluido = par.fluido
    approach = par.approach_K
    if not fonte_out_C <= fonte_in_C < processo_C:
        raise ValueError("A HTHP requer uma fonte abaixo da temperatura do processo.")
    # Limites nos terminais, com sub-resfriamento no condensador externo.
    T_evap = min(fonte_out_C, fonte_in_C - par.superaquecimento_K) - approach + 273.15
    T_cond = processo_C + approach + par.subresfriamento_K + 273.15
    p_baixa = propriedade(fluido, "P", "T", T_evap, "Q", 1)
    p_alta = propriedade(fluido, "P", "T", T_cond, "Q", 0)
    T_vapor = T_evap + par.superaquecimento_K
    T_liquido = T_cond - par.subresfriamento_K
    h_vapor = propriedade(fluido, "Hmass", "P", p_baixa, "T|gas", T_vapor)
    h_liquido = propriedade(fluido, "Hmass", "P", p_alta, "T|liquid", T_liquido)
    # Efetividade sobre a máxima troca entálpica, com vazões iguais no IHX.
    dh_IHX = par.eps_IHX * min(
        propriedade(fluido, "Hmass", "P", p_baixa, "T|gas", T_liquido) - h_vapor,
        h_liquido - propriedade(fluido, "Hmass", "P", p_alta, "T|liquid", T_vapor),
    )
    h_succao = h_vapor + dh_IHX
    h_valvula = h_liquido - dh_IHX
    s_succao = propriedade(fluido, "Smass", "P", p_baixa, "Hmass", h_succao)
    h_descarga_s = propriedade(fluido, "Hmass", "P", p_alta, "Smass", s_succao)
    w = (h_descarga_s - h_succao) / par.eta_compressor
    h_descarga = h_succao + w
    q_fonte = h_vapor - h_valvula
    q_util = h_descarga - h_liquido
    if min(w, q_fonte, q_util) <= 0:
        raise ValueError("A HTHP precisa absorver calor e entregar calor útil.")
    carnot = (processo_C + 273.15) / (processo_C - fonte_in_C)
    return dict(cop=q_util / w, carnot=carnot, eta_II=q_util / w / carnot,
                q_fonte_J_kg=q_fonte, q_util_J_kg=q_util, w_J_kg=w,
                p_Pa=(p_baixa, p_baixa, p_alta, p_alta, p_alta, p_baixa),
                h_J_kg=(h_vapor, h_succao, h_descarga, h_liquido, h_valvula, h_valvula))


def modelo_cascata(fonte_in_C, fonte_out_C, processo_C, par=ParametrosCiclos()):
    # O approach do estágio superior já inclui a diferença mínima
    # no trocador intermediário. A transferência é isotérmica no lado quente.
    par_inferior = replace(par, fluido=par.fluido_inferior)

    def estagios(intermediaria_C):
        inferior = modelo_hthp(fonte_in_C, fonte_out_C, intermediaria_C, par_inferior)
        superior = modelo_hthp(intermediaria_C, intermediaria_C, processo_C, par)
        return inferior, superior

    def trabalho_especifico(intermediaria_C):
        inferior, superior = estagios(intermediaria_C)
        fracao_intermediaria = 1.0 - 1.0 / superior["cop"]
        return 1.0 / superior["cop"] + fracao_intermediaria / inferior["cop"]

    T_critica_C = PropsSI("Tcrit", par.fluido_inferior) - 273.15
    T_inter_max_C = T_critica_C - 5.0 - par.approach_K - par.subresfriamento_K
    limites = (fonte_in_C + 5.0, min(T_inter_max_C, processo_C - par.approach_K))
    if limites[0] >= limites[1]:
        raise ValueError("O intervalo de temperatura intermediária da cascata está vazio.")
    resultado = minimize_scalar(
        trabalho_especifico, bounds=limites, method="bounded", options={"xatol": 0.01},
    )
    if not resultado.success:
        raise RuntimeError(f"A otimização da cascata falhou: {resultado.message}.")
    inferior, superior = estagios(resultado.x)
    cop = 1.0 / resultado.fun
    carnot = (processo_C + 273.15) / (processo_C - fonte_in_C)
    return dict(cop=cop, carnot=carnot, eta_II=cop / carnot,
                intermediaria_C=resultado.x, inferior=inferior, superior=superior)
