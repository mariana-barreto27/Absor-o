"""Verificações de balanço e de admissibilidade dos modelos do artigo."""

from math import isclose
from unittest import TestCase

import numpy as np

from aht_artigo import (
    PONTO_INICIAL, CondicoesArtigo, ParTrabalho, avaliar_ciclo, dimensionar_areas,
    flash_valvula, producao_vapor_kg_s,
)
from aht_otimizacao import (
    DT_MIN_K, area_especifica, otimizar_numerico, residuos_sqr, resolver_sqr,
    temperaturas_terminais,
)
from ciclos_alternativos import modelo_cascata, modelo_hthp, modelo_orc


class TestAHT(TestCase):
    def setUp(self):
        self.cc = CondicoesArtigo()
        self.par = ParTrabalho("Water", "LiBr")

    def test_estados_e_balancos(self):
        ciclo = avaliar_ciclo(PONTO_INICIAL, self.cc, self.par)
        est, vazoes = ciclo["estados"], ciclo["vazoes"]
        self.assertAlmostEqual(ciclo["potencias"]["residuo_W"], 0, places=7)
        self.assertAlmostEqual(vazoes["m_rica_kg_s"] * est["x3"],
                               vazoes["m_pobre_kg_s"] * est["x6"])
        self.assertAlmostEqual((est["T4_C"] - est["T5_C"]) / (est["T3_C"] - est["T5_C"]), 0.8)
        self.assertAlmostEqual(self.cc.f * (est["h3_J_kg"] - est["h2_J_kg"]),
                               (self.cc.f - 1) * (est["h4_J_kg"] - est["h5_J_kg"]))
        _, x_liquido, q = flash_valvula(est, self.par)
        self.assertGreater(q, 0)
        self.assertAlmostEqual(x_liquido * (1 - q), est["x3"])
        self.assertAlmostEqual(producao_vapor_kg_s(self.cc) * 3600, 196.18, places=2)

    def test_min_max_e_sqr(self):
        min_max = otimizar_numerico(self.cc, self.par)
        sqr = resolver_sqr(self.cc, self.par, min_max)
        areas = []
        for ponto in (min_max, sqr):
            ciclo = avaliar_ciclo(ponto, self.cc, self.par)
            self.assertEqual(ponto[3], 0.8)
            self.assertGreater(np.min(temperaturas_terminais(ciclo)), DT_MIN_K)
            areas.append(dimensionar_areas(ciclo["cargas_W"], ciclo["diferencas_K"]))
        self.assertLess(area_especifica(areas[0], self.cc), area_especifica(areas[1], self.cc))
        self.assertLess(np.max(np.abs(residuos_sqr(sqr, ciclo, areas[1], self.cc))), 1e-7)


class TestCiclosAlternativos(TestCase):
    def test_orc(self):
        ciclo = modelo_orc(90, 80, 25, 35)
        self.assertAlmostEqual(ciclo["q_in_J_kg"], ciclo["q_out_J_kg"] + ciclo["w_J_kg"])
        self.assertTrue(0 < ciclo["eta"] < ciclo["carnot"])
        self.assertAlmostEqual(ciclo["eta"], 0.062, places=3)
        with self.assertRaises(ValueError):
            modelo_orc(50, 40, 25, 35)

    def test_hthp_e_cascata(self):
        ciclo = modelo_hthp(90, 80, 120)
        self.assertAlmostEqual(ciclo["q_fonte_J_kg"] + ciclo["w_J_kg"], ciclo["q_util_J_kg"])
        self.assertTrue(1 < ciclo["cop"] < ciclo["carnot"])
        cascata = modelo_cascata(25, 15, 120)
        self.assertTrue(1 < cascata["cop"] < cascata["carnot"])
        baixo, alto = cascata["inferior"], cascata["superior"]
        carga_intermediaria = 1 - 1 / alto["cop"]
        self.assertTrue(isclose(1 / cascata["cop"], 1 / alto["cop"] + carga_intermediaria / baixo["cop"]))
