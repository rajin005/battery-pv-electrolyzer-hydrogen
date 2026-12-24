"""PEM electrolyzer hydrogen model driven by simulated electrical power (step 13).
Voltage-current model: equations and Table 3/4 values of Liso et al. 2018 (doi 10.3390/en11123273), with two parameters
(anode exchange current density, membrane area resistance at 60 C) refitted to the measured 60 C curve digitised from their Fig. 5
(liso_fig5_60C_digitized.csv). Temperature scaling of the membrane resistance uses their D_H+ values. Checked against the
independent round-robin voltages of Bender et al. 2019 (doi 10.1016/j.ijhydene.2019.02.074) at 1 A/cm2.
Faradaic loss from hydrogen crossover (Liso Eq. 45-49, 1 atm) is included; unit conversion of kH2 not independently confirmed."""
import numpy as np
R_, Fc, M = 8.314, 96485.33, 2.01588e-3
LN_IA, ASR60 = -17.41377886902424, 0.1733325230602968
def psat(T): return 6.1094*np.exp(17.625*(T-273.15)/((T-273.15)+243.04))/1013.25
def E_rev(T): return 1.229-8.46e-4*(T-298.15)+R_*T/(2*Fc)*np.log((1-psat(T))**1.5)
def cell_voltage(j, T):
    j = np.maximum(j, 1e-9); asr = ASR60*(T/333.15)*(1.0 if T < 343 else 2.4/3.0)
    gc = 0.75*0.3e-3*6/(21.45*2.7e-7); ic = 1e-3*gc*np.exp(-4.3e3/R_*(1/T-1/298.0))
    ia = np.exp(LN_IA)*np.exp(-76e3/R_*(1/T-1/298.0))
    return E_rev(T)+R_*T/(1.2*Fc)*np.arcsinh(j/(2*ia))+R_*T/(0.5*Fc)*np.arcsinh(j/(2*ic))+asr*j
def faradaic(j, T, p_h2=101325.0):
    cross = 2*Fc*6.6e-13*np.exp(-21030/(R_*T))*p_h2/175e-4
    return np.clip(1-cross/np.maximum(j, 1e-9), 0, 1)
_jj = np.linspace(1e-4, 4, 4000)
def kg_from_power(P_kW, rating_kW, j_rated=1.5, T=353.15):
    """hydrogen (kg) per hour of constant power P_kW (hourly series; scale is kA per (A/cm2), so x1000 to A), stack rated rating_kW at j_rated A/cm2"""
    p = _jj*cell_voltage(_jj, T); scale = rating_kW/(j_rated*cell_voltage(j_rated, T))
    P = np.minimum(np.asarray(P_kW, float), rating_kW); j = np.interp(P/scale, p, _jj)
    return np.where(P > 0.01, 1000*j*scale*faradaic(j, T)/(2*Fc)*M*3600, 0.0)
