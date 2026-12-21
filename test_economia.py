import unittest
import numpy as np
from analise_economica import *

class TestEconomics(unittest.TestCase):
    def test_article_reference(self):
        self.assertLess(abs(custo_aht(55.8,"ACH")/49000-1),.01)
        self.assertLess(abs(custo_aht(55.8)/74000-1),.01)
        self.assertAlmostEqual(custo_aht(55.8)/custo_aht(55.8,"ACH"),1.5)
    def test_units_and_nan(self):
        data=custo_aht(np.array([55.8,np.nan]))
        self.assertTrue(np.isnan(data[1]))
        self.assertRaises(ValueError,custo_aht,0)
        self.assertRaises(ValueError,custo_aht,np.inf)
        self.assertAlmostEqual(custo_hthp(120)*120,35957.18549,places=4)
    def test_comparison(self):
        c=comparar_sistemas_economia(120,55.8,120/21,120/56)
        self.assertAlmostEqual(c["ORC + HTHP (small lift)"],66000)
        self.assertAlmostEqual(c["ORC + HTHP (high lift)"],136000)
        self.assertAlmostEqual(c["ORC + ESG"],(120/.98)*(58+2000))
    def test_break_even(self):
        x=200
        y=limite_preco_orc(74000,120,21,x)
        self.assertAlmostEqual(120*x+21*y,74000)

if __name__=="__main__":unittest.main()
