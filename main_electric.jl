using Plots, LinearAlgebra, DelimitedFiles, JLD, TickTock, CUDA
include("funct_combine.jl")

CUDA.device!(2)  # select GPU device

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
bb = 4                                # magnetic field for InSb, unit is Tesla
d  = 2*1e-9                           # unit is meter 

kF = μ / (ħ * vF)                     # Fermi wavevector, in unit of m^(-1)        
ns = kF^2 / pi                        # carrier density, in unit of m^(-2) 

T1 = 300*K_to_meV                     # from Kelvin to meV
T2 = 400*K_to_meV

Nw = 150              
ww = range(0.01, 50, length = Nw)        # meV
dw = ww[2] - ww[1]

Nq = 400
qq = range(2e5, 8e7, length = Nq) 
dq = qq[2] - qq[1]

Nϕ = 300  #tested
ϕq = range(0, 2*π, length = Nϕ+1)[1:end-1]
dϕ = ϕq[2] - ϕq[1]
ϕq = ϕq .+ 1e-5

Nk = 2^9
kk = range(0.1*kF, 1.9*kF, length = Nk) 
dk = kk[2] - kk[1]

Nθ = 2^8
θk = range(0, 2*π, length = Nθ+1)[1:end-1]
dθ = θk[2] - θk[1]

kk_d = CuArray{Float32}(kk)
θk_d = CuArray{Float32}(θk)
qq_d = CuArray{Float32}(qq)
ϕq_d = CuArray{Float32}(ϕq)
ww_d = CuArray{Float32}(ww)

scale = 1e42   # to make FF larger, for GPU calculation

#------------- photonic flux factor Φ multiplied by other stuff -------------
# Nη = 10
# η_list = range(0.001, 0.02 ,length = Nη)

η_list1 = range(0.001, 0.05, length = 20)
η_list2 = range(0.06, 1, length = 40)
η_list = vcat(η_list1, η_list2)
Nη = length(η_list)

Ie = zeros(Nη)
for iη = 1: Nη
    # print(iη)
    η = η_list[iη]

    FF = zeros(Nw, Nq, Nϕ)    # FF = e0^2 * ħ * abs(γ0) * Φ / (ϵ0 * ω^2)
    Threads.@threads for m in 1:Nw
        w  = ww[m]
        k0 = w / ħc

        factor = e0^2 * ħ^3 / (ϵ0 * w^2)    # mev_to_J is cancelled by denominator in L in calculating current
        dN = 1 / (exp(w / T2) -1) - 1 / (exp(w / T1) -1) # Bose distribution difference

        ϵ1, ϵ2, ϵ3 = dielec_InSb(w, bb)
        ϵ_InSb = [ϵ1 0 1im*ϵ2; 0 ϵ3 0; -1im*ϵ2 0 ϵ1]

        σ = G0 * μ / (2*η - 1im*w)

        @inbounds for i in 1:Nq, j in 1:Nϕ
            q = qq[i]
            ϕ = ϕq[j]
            
            if q > (k0 + 2*dq)   # avoid calculating near q = k0        
                γ0 = 1im * sqrt(q^2 - k0^2)
                XX = exp(2im*γ0*d)

                rp_1 = 1 / (2 * ϵ0 * w / (ħ*γ0*σ) + 1)
                rp_2 = reflect_MO(k0, abs(q), ϕ, γ0, ϵ_InSb)
                Phi = imag(rp_2) * abs2(1 - rp_1) / abs2(1 - rp_1*rp_2*XX)

                FF[m,i,j] = factor * abs(γ0) * Phi * dN 
            end
        end
    end
    dX = (dθ*dk*dϕ*dq*dw / (2*pi)^5) / ħ
    FF = FF .* (dX * scale)  # integral measure and scale included to make FF larger

    # # #-------------transfer data to GPU-------------
    FF_d = CuArray{Float32}(FF)
    II_d = CuArray{Float32}(undef, Nk, Nθ)
    #-------------caculate the current-------------
    threads = (16, 8)
    blocks = (cld(Nk, threads[1]), cld(Nθ, threads[2]))
    @cuda blocks=blocks threads=threads Current_Dirac(II_d, Nk, Nθ, Nw, Nq, Nϕ,
        kk_d, θk_d, qq_d, ϕq_d, ww_d, FF_d, Float32(η), Float32(T1), Float32(μ), Float32(vF), Float32(ħ))
    synchronize()

    II_h = Array(II_d)
    II_h[isnan.(II_h)] .= 0
    II_h[isinf.(-II_h)] .= 0

    Ie[iη] = sum(II_h) * (-8*e0 / (η*meV_to_J * scale))       # in units of A/m
end
vd = Ie ./ (-e0 * ns)          # in units of m/s

# plot(η_list, vd * 1e18)

writedlm("data_vd_B4_d2_erratum.dat", [η_list Ie vd])