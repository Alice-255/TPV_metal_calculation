using Plots, LinearAlgebra, DelimitedFiles, JLD, TickTock, QuadGK
include("funct_combine.jl")

K_to_meV = 0.0862       # 1Kelvin = 0.0862meV
meV_to_J = 1.6022e-22   # 1meV = 1.6022e-22 Joule

#-------------constant--------------------
const m0 = 9.10938e-31          # free electron mass
const ϵ0 = 8.854e-12            # F/m
const μ0 = 4*pi*1e-7
const G0 = 7.748091729*1e-5     # 2*e^2/h, unit is Siemens
const ħ  = 6.582119569*1e-13    # meV·s
const c  = 2.99792458*1e8
const ħc = 1.973e-4             # meV m

#-------------parameters-------------------
μ  = 150                        # chemical potential (meV)
vF = 1e6                        # m/s
bb = 4                          # Tesla
d  = 2*1e-9                     # meter      

kF = μ / (ħ * vF)                 
ns = kF^2 / pi    
me = ħ*kF / vF * meV_to_J                

T1 = 300*K_to_meV
T2 = 400*K_to_meV

Nw = 401            
ww = range(0.01, 220, length = Nw)        # meV
dw = ww[2] - ww[1] 

qm = 8 / d

#------------- eta Loop Settings -------------------
η_list1 = range(0.001, 0.05, length = 40)
η_list2 = range(0.06, 1, length = 60)
η_list = vcat(η_list1, η_list2)
Nη = length(η_list)

FF = zeros(Nη)
HH = zeros(Nη)
vd = zeros(Nη)
tick()
for i in 1:Nη
    η = η_list[i]

    Hw_η = zeros(Nw)
    Fw_η = zeros(Nw)
    Threads.@threads for m = 1:Nw
        w  = ww[m]
        k0 = w / ħc

        ϵ1, ϵ2, ϵ3 = dielec_InSb(w, bb)
        ϵ_InSb = [ϵ1 0 1im*ϵ2; 0 ϵ3 0; -1im*ϵ2 0 ϵ1]
        σ = G0 * μ / (2*η - 1im*w)
        dN = 1 / (exp(w / T2) -1) - 1 / (exp(w / T1) -1) 

        function integ_q(q)
            γ0 = 1im * sqrt(Complex(q^2 - k0^2)) 
            XX = exp(2im*γ0*d)
            rp_1 = 1 / (2 * ϵ0 * w / (ħ*γ0*σ) + 1)

            function integ_phi(ϕ)
                rp_2 = reflect_MO(k0, q, ϕ, γ0, ϵ_InSb)
                ξ = 4*imag(rp_1)*imag(rp_2)*XX / abs2(1 - rp_1*rp_2*XX)

                H_tem = q * w * ξ 
                F_tem = q * (q*cos(ϕ)) * ξ
                return [H_tem, F_tem]
            end
            phi_res, _ = quadgk(integ_phi, 0, 2π, rtol=1e-4)
            return phi_res .* dN
        end

        q0 = k0 * (1 + 1e-6) # aviod singularity
        if q0 < qm  # integrate from q0 to qm
            total_res, _ = quadgk(integ_q, q0, qm, rtol=1e-4)
            Hw_η[m] = total_res[1]
            Fw_η[m] = total_res[2]
        else
            Hw_η[m] = 0.0
            Fw_η[m] = 0.0
        end
    end # end frequency loop
    factor = (1 / (2*π)^3) * meV_to_J 
    HH[i] = sum(Hw_η) * dw * factor / ħ 
    FF[i] = sum(Fw_η) * dw * factor 

    vd[i] = FF[i] / ((2*η/ħ) * me * ns)
end # end eta loop
tock()

# plot(η_list, vd)

writedlm("data_vsc_B4_d2.dat", [η_list HH FF vd])