"""Testes de integração da varredura térmica e econômica."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

import analise_artigo  # Detecta imports quebrados no script completo.
from analise_economica import custo_aht, export_cost_grid, setup_style
from aht_artigo import CondicoesArtigo
from aht_varredura import calcular_malha, T_fonte, T_resf
from hpdac_plotstyle import COLORS, MM


class TestIntegracao(TestCase):
    def test_setup_style(self):
        _, cores, mm = setup_style()
        self.assertEqual(cores, COLORS)
        self.assertEqual(mm, MM)

    def test_export_cost_grid(self):
        with TemporaryDirectory() as pasta:
            caminho = export_cost_grid(
                (90,), (25, 30), np.array([[0.465, np.nan]]), 120, pasta,
                status=[["convergiu", "limite_equilibrio_absorvedor"]],
                cop=[[0.486, np.nan]],
            )
            with caminho.open(newline="", encoding="utf-8") as arquivo:
                valido, inviavel = list(csv.DictReader(arquivo))
            self.assertAlmostEqual(float(valido["area_four_m2"]), 55.8)
            self.assertAlmostEqual(float(valido["c_AHT_USD"]), custo_aht(55.8))
            self.assertEqual(float(valido["COP"]), 0.486)
            self.assertEqual(inviavel["status"], "limite_equilibrio_absorvedor")
            self.assertTrue(np.isnan(float(inviavel["c_ACH_USD"])))
            self.assertTrue(np.isnan(float(inviavel["area_four_m2"])))
            with self.assertRaises(ValueError):
                export_cost_grid((90,), (25,), [[0.465]], 120, pasta,
                                 cop=[[0.486, 0.487]])

    def test_varredura_capacidades(self):
        cc = CondicoesArtigo()
        a, cop, q_fonte, cop_eq, q_evap, q_cond, status = calcular_malha(
            cc, incluir_calor=True, incluir_cop_equivalente=True,
            incluir_refrigeracao=True, incluir_status=True,
        )
        forma = (len(T_fonte), len(T_resf))
        self.assertEqual(a.shape, forma)
        viaveis = status == "convergiu"
        self.assertEqual(viaveis.sum(), 16)
        self.assertTrue(np.all(viaveis == np.isfinite(a)))
        for dados in (cop, q_fonte, cop_eq, q_evap, q_cond):
            self.assertTrue(np.all(np.isfinite(dados[viaveis])))
            self.assertTrue(np.all(np.isnan(dados[~viaveis])))
        np.testing.assert_allclose(q_fonte[viaveis] * cop[viaveis],
                                   cc.Q_abs_W / 1000)
        self.assertTrue(np.all(q_fonte[viaveis] > q_evap[viaveis]))
        self.assertTrue(np.all(q_evap[viaveis] > 0))
        # Q_cond = Q_fonte + W_bombas - Q_abs.
        self.assertTrue(np.all(q_cond[viaveis] >= q_fonte[viaveis] - cc.Q_abs_W / 1000))
