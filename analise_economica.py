"""Economic post-processing of the AHT model in Lex et al., Paper_AHT_v2 (2).

Cost basis: USD as in the paper (EUR/USD = 1.12 on 17 Oct 2026).
No inflation, operating cost, or new thermodynamic assumptions.
Reference examples use PAPER values, not recalculated thermodynamic results.
"""
from pathlib import Path
import argparse
import csv
import numpy as np

ACH_COEFFICIENT = 8335.0
AREA_EXPONENT = 0.44
AHT_MARKUP = 1.50
EUR_TO_USD = 1.12
HP_LOWER_USD_KWTH = 200.0
ORC_LOWER_USD_KWEL = 2000.0
ORC_UPPER_USD_KWEL = 2800.0
ESG_USD_KWEL = 58.0
ETA_ESG = 0.98

def custo_aht(area_m2, base="AHT"):
    """PEC [USD]; input is sum of FOUR main exchanger areas, Eq. (10).
    NaN preserved. Zero/negative/infinite areas are rejected."""
    a = np.asarray(area_m2, dtype=float)
    if np.any(np.isinf(a) | (a <= 0)):
        raise ValueError("Area must be positive and finite, or NaN.")
    if base not in ("ACH", "AHT"):
        raise ValueError("base must be ACH or AHT")
    c = ACH_COEFFICIENT * a**AREA_EXPONENT
    c = c * (AHT_MARKUP if base == "AHT" else 1)
    return float(c) if c.ndim == 0 else c

def custo_especifico_area(area_m2, base="AHT"):
    """USD m^-2."""
    return custo_aht(area_m2, base) / np.asarray(area_m2, dtype=float)

def custo_hthp(Q_util_kW):
    """Specific cost per Eq. (17), converted to USD/kWth."""
    if Q_util_kW <= 0:
        raise ValueError("Heating capacity must be positive.")
    return EUR_TO_USD * 1521 * Q_util_kW**(-0.363)

# Legacy comparison helpers; not used in the AHT-only execution.
def comparar_sistemas_economia(Q_util_kW, area_m2, cop_small, cop_high,
                               c_hp=HP_LOWER_USD_KWTH,
                               c_orc=ORC_LOWER_USD_KWEL,
                               c_esg=ESG_USD_KWEL, eta_esg=ETA_ESG):
    """Common purchased equipment cost, USD, for the four configurations.

    COPs are electric heating COPs; area is the four-exchanger sum.
    c_hp in USD/kW useful heat, c_orc and c_esg in USD/kW electrical.
    Installation not included. AHT area may be NaN if infeasible.
    """
    if not (Q_util_kW > 0 and cop_small > 1 and cop_high > 1 and
            0 < eta_esg <= 1 and min(c_hp, c_orc, c_esg) >= 0):
        raise ValueError("Invalid performance/cost parameters.")
    W_small = Q_util_kW / cop_small
    W_high = Q_util_kW / cop_high
    W_esg = Q_util_kW / eta_esg
    return {
        "AHT (ACH price basis)": custo_aht(area_m2, "ACH"),
        "AHT (current AHT price basis)": custo_aht(area_m2, "AHT"),
        "ORC + HTHP (small lift)": Q_util_kW*c_hp + W_small*c_orc,
        "ORC + HTHP (high lift)": Q_util_kW*c_hp + W_high*c_orc,
        "ORC + ESG": W_esg*(c_esg+c_orc),
    }

def limite_preco_orc(C_aht_USD, Q_util_kW, W_orc_kW, c_heat_USD_kWth):
    """Break-even ORC specific price [USD/kWel], Fig. 13.
    Negative result means heat-generator cost alone exceeds AHT cost.
    For ESG convert electrical specific price to useful-heat basis first.
    """
    if Q_util_kW <= 0 or W_orc_kW <= 0 or C_aht_USD <= 0:
        raise ValueError("Positive duty, ORC capacity and AHT price required.")
    return (C_aht_USD - Q_util_kW*np.asarray(c_heat_USD_kWth))/W_orc_kW

def rss_asymmetric(deviations_percent):
    """Independent relative perturbations, preserving asymmetric bounds."""
    a=np.asarray(deviations_percent,dtype=float)
    return np.sqrt(np.sum(np.minimum(a,0).min(axis=1)**2))/100, np.sqrt(np.sum(np.maximum(a,0).max(axis=1)**2))/100

def setup_style():
    """Usa o estilo HP-DAC que acompanha o projeto."""
    import matplotlib.pyplot as plt
    from hpdac_plotstyle import COLORS, MM
    return plt, COLORS, MM


def save(fig, plt, folder, name):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(folder/f"{name}.png",bbox_inches="tight",dpi=600)
    plt.close(fig)

def export_cost_grid(T_fonte, T_resf, area_especifica, Q_util_kW,
                     pasta="figures", *, status=None, cop=None):
    """Exporta a malha econômica; entradas em m²/kW, custos em USD.

    Conserva cenários inviáveis em NaN e registra a potência usada na
    conversão da área específica para a área dos quatro trocadores.
    """
    a = np.asarray(area_especifica, dtype=float)
    forma = (len(T_fonte), len(T_resf))
    if a.shape != forma:
        raise ValueError("Area matrix dimensions do not match temperatures.")
    if not np.isfinite(Q_util_kW) or Q_util_kW <= 0:
        raise ValueError("Positive finite duty required.")
    if status is None:
        status = np.where(np.isfinite(a), "convergiu", "sem_solucao")
    if cop is None:
        cop = np.full(forma, np.nan)
    status, cop = np.asarray(status), np.asarray(cop, dtype=float)
    if status.shape != forma or cop.shape != forma:
        raise ValueError("Status and COP matrices must match the area matrix.")

    area_total = a * Q_util_kW
    c_ach = custo_aht(area_total, "ACH")
    c_aht = custo_aht(area_total, "AHT")
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / "aht_cost_grid.csv"
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        w = csv.writer(arquivo)
        w.writerow(("source_C", "cooling_C", "status", "Q_util_kW",
                    "area_m2_per_kW", "area_four_m2", "COP",
                    "c_ACH_USD", "c_AHT_USD"))
        for i, fonte in enumerate(T_fonte):
            for j, resf in enumerate(T_resf):
                w.writerow((fonte, resf, status[i, j], Q_util_kW,
                            a[i, j], area_total[i, j], cop[i, j],
                            c_ach[i, j], c_aht[i, j]))
    return caminho


def plot_cost_maps(T_fonte, T_resf, area_especifica, Q_util_kW,
                   pasta="figures"):
    """Direct integration with aht_varredura.py; rows = source, columns = cooling.
    area_especifica must be in m²/kW, Eq. (10). NaN cells remain infeasible.
    Each point represents a separately sized AHT (not off-design).
    """
    T_fonte=np.asarray(T_fonte,dtype=float)
    T_resf=np.asarray(T_resf,dtype=float)
    a=np.asarray(area_especifica,dtype=float)
    if a.shape != (len(T_fonte),len(T_resf)):
        raise ValueError("Area matrix dimensions do not match temperatures.")
    if Q_util_kW <= 0:
        raise ValueError("Positive duty required.")
    if not np.isfinite(a).any():
        print("No feasible design points; economic maps skipped.")
        return {base: np.full_like(a, np.nan) for base in ("ACH", "AHT")}
    plt,colors,MM=setup_style()
    import matplotlib.colors as mc
    costs = {base:custo_aht(a*Q_util_kW,base)/1000 for base in ("ACH","AHT")}
    vmin=min(np.nanmin(x) for x in costs.values())
    vmax=max(np.nanmax(x) for x in costs.values())
    norm=mc.Normalize(vmin=vmin,vmax=vmax)
    for base,z in costs.items():
        fig,ax=plt.subplots(figsize=(190*MM,120*MM))
        cmap=plt.get_cmap("cividis").copy()
        cmap.set_bad("#e4e4e4")
        im=ax.imshow(np.ma.masked_invalid(z), origin="lower", aspect="auto", cmap=cmap, norm=norm)
        ax.grid(False)
        ax.set_xticks(range(len(T_resf)),[f"{x:g}" for x in T_resf])
        ax.set_yticks(range(len(T_fonte)),[f"{x:g}" for x in T_fonte])
        ax.set_xlabel(r"Cooling water inlet temperature [$^{\circ}$C]")
        ax.set_ylabel(r"Waste heat inlet temperature [$^{\circ}$C]")
        if z.size <= 100:
            for i,j in np.ndindex(z.shape):
                if np.isfinite(z[i,j]):
                    color="white" if norm(z[i,j]) < .55 else "black"
                    ax.text(j,i,f"{z[i,j]:.1f}",ha="center",va="center",color=color,fontsize=10)
                else:
                    ax.text(j,i,"—",ha="center",va="center",color="#505050")
        fig.colorbar(im,ax=ax,label="Purchased equipment cost [kUSD]")
        ax.set_title(f"{base} price basis, {Q_util_kW:g} kW")
        save(fig,plt,pasta,f"capex_map_{base}_{Q_util_kW:g}kW")
    return costs

def reference_results(out):
    """Published AHT areas from Table 2 and Fig. 3.
    170 kW is an explicitly labeled constant-specific-area extrapolation."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    plt,colors,MM=setup_style()

    # Table 3 and Fig. 5.
    fig,ax=plt.subplots(figsize=(190*MM,120*MM))
    A=np.linspace(30,500,500)
    ax.plot(A,custo_especifico_area(A,"ACH"),color=colors[0],label="ACH correlation",ls="-",marker="none")
    ax.plot(A,custo_especifico_area(A,"AHT"),color=colors[2],label="AHT correlation (+50%)",ls="--",marker="none")
    ax.plot([126,210,420],[567,405,296],ls="none",marker="s",color=colors[0],label="ACH manufacturer data")
    ax.plot([42,105,175,350],[1670,781,561,496],ls="none",marker="^",color=colors[2],label="AHT manufacturer data")
    ax.set_xlabel(r"Heat exchanger area [m$^2$]")
    ax.set_ylabel(r"Specific area cost [USD m$^{-2}$]")
    ax.legend()
    save(fig,plt,out,"cost_correlation")

    cases=[
        ("Article: 90/25 C, MIN/MAX",120,55.8),
        ("Article: 90/25 C, SQR",120,58.2),
        ("Article: 90/15 C",120,36.0),
        ("Article: 80/15 C",120,129.2),
        ("170 kW extrapolation at 90/25 C (same specific area)",170,79.05),
        ("Historical preliminary 170 kW pinch case, 100/30 C",170,32.2),
    ]
    with open(out/"aht_cost_cases.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["case","Q_util_kW","area_four_m2","c_ACH_USD","c_AHT_USD"])
        for label,q,a in cases:
            w.writerow([label,q,a,round(custo_aht(a,"ACH"),2),round(custo_aht(a),2)])

    print("Reference ACH / AHT cost [USD]:",custo_aht(55.8,"ACH"),custo_aht(55.8))
    print(f"Reference results written to {out}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="figures_economia")
    p.add_argument("--map-csv",help="CSV with source_C,cooling_C,area_m2_per_kW (NaN allowed)")
    p.add_argument("--duty",type=float,default=120)
    args=p.parse_args()
    reference_results(args.out)
    if args.map_csv:
        data=np.genfromtxt(args.map_csv,names=True,delimiter=",",encoding="utf-8")
        data=np.atleast_1d(data)
        tf=np.unique(data["source_C"])
        tr=np.unique(data["cooling_C"])
        area=np.full((len(tf),len(tr)),np.nan)
        seen=set()
        for r in data:
            i=np.searchsorted(tf,r["source_C"])
            j=np.searchsorted(tr,r["cooling_C"])
            if (i,j) in seen: raise ValueError("Duplicate temperature combination.")
            seen.add((i,j))
            area[i,j]=r["area_m2_per_kW"]
        plot_cost_maps(tf,tr,area,args.duty,args.out)

if __name__=="__main__":
    main()
