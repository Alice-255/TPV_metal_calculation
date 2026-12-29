using Plots, LinearAlgebra, DelimitedFiles

K_to_meV = 0.0862           # 1Kelvin = 0.0862meV
meV_to_J = 1.60217663e-22   # 1meV = 1.6022e-22 Joule

#-------------constant--------------------
const m0 = 9.10938e-31          # free electron mass: 9.10938e-31 kg
const ϵ0 = 8.854e-12            # F/m
const μ0 = 4*pi*1e-7
const G0 = 7.748091729*1e-5     # 2*e^2/h, unit is Siemens
const ħ  = 6.582119569*1e-13	# meV·s     1rad/s -> 6.582119569*1e-13 meV
const c  = 2.99792458*1e8
const ħc = 1.973e-4             # 0.1973 eV \mu m = 1.973e-4 meV m
const e0 = 1.60217663e-19       # in unites of Coulomb

#-------------parameters-------------------
μ  = 150                              # in unites of meV  
vF = 1e6                              # m/s, Fermi velocity
η  = 0.1
     
ww = range(0.001, 50, length = 150)        # meV

q = 4e7  # unit is m^{-1}

σ = (G0 * μ) ./ (2*η .- 1im*ww)
γ0 = 1im * sqrt.(q^2 .- (ww ./ ħc).^2)
rp_1 = 1 ./ (2 * ϵ0 * ww ./ (ħ.*γ0.*σ) .+ 1)

tt_p = abs2.(1 .- rp_1)

# plot(ww, imag(rp_1))
# plot!(ww, tt_p)

# writedlm("data_rt_eta0.1.dat", [ww imag(rp_1) tt_p])