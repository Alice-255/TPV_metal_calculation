using Plots, LinearAlgebra, DelimitedFiles, JLD, TickTock
include("funct_combine.jl")
K_to_meV = 0.0862       # 1Kelvin = 0.0862meV
meV_to_J = 1.6022e-22   # 1meV = 1.6022e-22 Joule

#-------------constant--------------------
const m0 = 9.10938e-31          # free electron mass: 9.10938e-31 kg
const ϵ0 = 8.854e-12            # F/m
const μ0 = 4*pi*1e-7
const G0 = 7.748091729*1e-5     # 2*e^2/h, unit is Siemens
const ħ  = 6.582119569*1e-13	# meV·s     1rad/s -> 6.582119569*1e-13 meV
const c  = 2.99792458*1e8
const ħc = 1.973e-4             # 0.1973 eV \mu m = 1.973e-4 meV m

#-------------parameters-------------------
μ  = 150                           # in unites of meV 
vF = 1e6                           # m/s, Fermi velocity        
η  = 0.5
bb = 4                             # magnetic field for InSb, unit is Tesla
d  = 2*1e-9                        # unit is meter 

Nw = 300
ww = range(0, 50, length = Nw)    # meV
dw = ww[2] - ww[1] 
ww = ww .+ 0.01*dw 

Nq = 401
qq = (0.2 / d) * range(-1.0, 1.0, length = Nq) 
dq = qq[2] - qq[1]
# qq = qq .+ 1e-3*dq

Phi = zeros(Nw, Nq)     # photon flux factor
for m in 1:Nw
    w  = ww[m]
    k0 = w / ħc

	ϵ1, ϵ2, ϵ3 = dielec_InSb(w, bb)
    ϵ_InSb = [ϵ1 0 1im*ϵ2; 0 ϵ3 0; -1im*ϵ2 0 ϵ1]

	σ = G0 * μ / (2*η - 1im*w)
    for n in 1:Nq
        q = qq[n]
        ϕ = (1 - sign(q)) * 0.5 * π + 1e-3

         if abs(q) > (abs(k0) + 3*dq)   # avoid calculating near q = k0
            γ0 = 1im * sqrt(q^2 - k0^2)
            XX = exp(2im*γ0*d)

            rp_1 = ħ*γ0*σ / (2 * ϵ0 * w + σ * γ0 * ħ)
            rp_2 = reflect_MO(k0, abs(q), ϕ, γ0, ϵ_InSb)

            Phi[m,n] = XX*imag(rp_2) * abs2(1 - rp_1) / abs2(1 - rp_1*rp_2*XX) # near-field
         end
    end
end

# w_q = (ħ^2 * kF) * abs.(qq) ./ me  # for parabolic band
w_q = (ħ * vF) * abs.(qq) 

heatmap(qq, ww, Phi, color=:coolwarm, clim = (0,0.5))  # , clim = (0,1)
# plot!(qq, w_q, lw=2, lc=:black)

# save("data_photonflux_eta0.5_B4_d2.jld", "q", qq, "w", ww, "Phi", Phi)
# writedlm("data_wq_eta0.5_B4_d2.dat", [qq w_q])