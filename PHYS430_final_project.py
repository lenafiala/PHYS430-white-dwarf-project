# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 10:59:38 2026

@author: lenaf
"""

import numpy as np
import matplotlib.pyplot as plt
import math
from datetime import datetime
from numpy import random
from scipy.optimize import curve_fit
from scipy.optimize import least_squares

#%% Global Constants

# gravitational constant g, mass of electron e, charge of electron q, mass of nucleon M, Planck's constant h
g = 6.6743*(10**(-11))
m = 9.109*(10**(-31))
q = 1.602*(10**(-19))
M = 1.6726*(10**(-27))
h_bar = 6.626*(10**(-34))/(2*np.pi)
N_list = [1.5e57,3e57]
M_sun = 1.989*(10**30)
M_list = np.array(N_list)*(1.672*10**(-27))/M_sun
c = 3*(10**8)
R_sun = 6.957*(10**8)
#%% Total Energy Plots

radius_list = np.linspace(1e6,1.4*(10**7),1000)

def energy_electron_nonrelat(radius_list,N):
    E_electron_nonrelat_list = []
    for R in radius_list:
        E_electron = ((h_bar**2)*(3*(np.pi**2)*N*0.5)**(5/3))/(10*(np.pi**2)*m)*(3/(4*np.pi*(R**3)))**(2/3)
        E_electron_nonrelat_list.append(E_electron)
    return np.array(E_electron_nonrelat_list)

def energy_gravitational(radius_list,N):
    E_gravitational_nonrelat_list = []
    for R in radius_list:
        E_gravitational = -(3*g*(N**2)*(M**2))/(5*R)
        E_gravitational_nonrelat_list.append(E_gravitational)
    return np.array(E_gravitational_nonrelat_list)

def energy_electron_relat(radius_list,N):    
    E_electron_relat_list = []
    for R in radius_list:
        E_electron = (h_bar*c)/(3*np.pi*R)*((9*np.pi*N*0.5)/4)**(4/3)
        E_electron_relat_list.append(E_electron)
    return np.array(E_electron_relat_list)

#%% Plots Pane
for N in N_list: 
    exp = int(math.log10(float(N)))
    E_electron_nonrelat = energy_electron_nonrelat(radius_list,N)
    E_gravitational_nonrelat = energy_gravitational(radius_list,N)
    E_tot_nonrelat = E_electron_nonrelat + E_gravitational_nonrelat
    label = N*1.672*10**(-27)/M_sun
    plt.plot(np.array(radius_list)/R_sun,np.array(E_tot_nonrelat)/1e43,label = rf"$M = {label:.2f}\,M_{{\odot}}$")

plt.title("Nonrelativistic core: Total Energy vs. Radius")
plt.xlabel("radius [R/$R_{\odot}$]")
plt.legend()
plt.grid()
plt.ylabel (r"energy [$10^{42}$J]")
# time = datetime.now()
# time_save = time.strftime("%Y-%m-%d-%H-%M-%S")
# plt.savefig(rf"C:\LENA.DATA\University of Southern California\Senior Year\PHYS430, General Relativity & Gravitation\{time_save}.png")

for N in N_list: 
    exp = int(math.log10(float(N)))
    E_electron_relat = energy_electron_relat(radius_list,N)
    E_gravitational_relat = energy_gravitational(radius_list,N)
    E_tot_relat = E_electron_relat + E_gravitational_relat
    label = N*1.672*10**(-27)/M_sun
    plt.plot(np.array(radius_list)/R_sun,E_tot_relat,label = rf"$M = {label:.2f}\,M_{{\odot}}$")

plt.title("Relativistic cores: Total Energy vs. Radius")
plt.xlabel("radius [R/$R_{\odot}$]")
#plt.xscale("log")
plt.yscale('symlog', linthresh=1e40)
plt.legend()
plt.grid()
plt.ylabel ("energy [J]")
time = datetime.now()
time_save = time.strftime("%Y-%m-%d-%H-%M-%S")
plt.savefig(rf"C:\LENA.DATA\University of Southern California\Senior Year\PHYS430, General Relativity & Gravitation\{time_save}.png")

#%% Mass-Radius Relation
mu_list = [2]
mass_list = list(np.linspace(0.05*M_sun,1.44*M_sun,1000))

def massradius(mass_list,mu):
    radius_list = []
    for M in mass_list:
        R = 0.012*((M/M_sun)**(-1/3))*((mu/2)**(-5/3))
        radius_list.append(R) # 0.012 prefactor is for dimensionless R/R_sun ratio --> don't divide by R_sun an additional time
    return radius_list

def chandramass(mass_list,mu):
    radius_list = []
    M_ch = 1.456*M_sun*((2/mu)**2)
    for M in mass_list:
        R = 0.0126*R_sun*((2/mu)**(5/3))*((M/M_sun)**(-1/3))*((1-((M/M_ch)**(4/3)))**(1/2))
        radius_list.append(R/R_sun)
    return radius_list
        
#%%
for mu in mu_list:
    radius_list = massradius(mass_list,mu)
    radius_list_chandra = chandramass(mass_list,mu)
    plt.plot(np.array(mass_list)/M_sun,np.array(radius_list_chandra),label=rf"Chandrasekhar theory")
    plt.plot(np.array(mass_list)/M_sun,np.array(radius_list),label=rf"Nonrelativistic cores")

plt.title("Mass-Radius Relation for White Dwarfs")
plt.xlabel("mass [M/$M_{\odot}$]")
plt.legend()
plt.grid()
plt.ylabel ("radius [R/$R_{\odot}$]")
time = datetime.now()
time_save = time.strftime("%Y-%m-%d-%H-%M-%S")
plt.savefig(rf"C:\LENA.DATA\University of Southern California\Senior Year\PHYS430, General Relativity & Gravitation\{time_save}.png")

#%% Cooling Curve
time_list = np.linspace(0.01,14,1000)
mu_list =[2]
#mass_list = list(np.linspace(0.2,0.5,0.75,1,1.2,1.44))
mass_list = (0.5,1,1.40)
def cooling(time_list,M):
    L_list = []
    for t in time_list:
        L = 4.3*(10**(-2))*M*(4**(-7/5))*(t**(-7/5))
        L_list.append(L)
    return L_list

#%%
for M in mass_list:
    exp = int(math.log10(float(M)))
    L_list = cooling(time_list,M)
    plt.plot(np.array(time_list),np.array(L_list),label = rf"{M} $M_{{\odot}}$")

plt.title("Cooling Curve of White Dwarfs")
plt.yscale('log')
plt.xlabel("Time [Gyrs]")
plt.ylabel("Luminosity [L/$L_{\odot}$]")
plt.grid()
plt.legend()
time = datetime.now()
time_save = time.strftime("%Y-%m-%d-%H-%M-%S")
plt.savefig(rf"C:\LENA.DATA\University of Southern California\Senior Year\PHYS430, General Relativity & Gravitation\{time_save}.png")
