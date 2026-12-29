function dielec_InSb(w, bb) #The unit of b is Tesla
    wL = 3.62e13*ħ
    wT = 3.39e13*ħ
    Γ  = 5.65e11*ħ
    γ  = 3.39e12*ħ
    wp = 3.14e13*ħ
    wc = bb*8.02e12*ħ

    ϵ_inf = 15.7
    AA = 1 .+ (wL^2-wT^2) ./ (wT^2 .-w.^2 .-1im*Γ*w)

    ϵ_1 = ϵ_inf*(AA .+ (wp^2).*(w.+1im*γ) ./ (w.*(wc^2 .-(w.+1im*γ).^2)))  #epsilon_d
    ϵ_2 = -ϵ_inf*(wp^2)*wc ./ (w.*((w.+1im*γ).^2 .- wc^2))  #epsilon_a
    ϵ_3 = ϵ_inf*(AA .- (wp^2) ./ (w.*(w.+1im*γ)))  #epsilon_p
   
    if length(w)==1
        return ϵ_1[1], ϵ_2[1], ϵ_3[1]
    else
        return ϵ_1, ϵ_2, ϵ_3
    end
end


function reflect_metal(w, γ0, σ)  # w is energy，include ϵ_r in the presence of a substrate     
    rs = - μ0*σ*w / (2ħ * γ0 + μ0 * σ * w)
    rp = ħ*γ0*σ / (2 * ϵ0 * w + σ * γ0 * ħ) 

    RR = [rs 0; 0 rp]
    TT = [(1 + rs) 0; 0 (1 - rp)]

   return RR, TT
end


function reflect_MO(k0, q, ϕ, γ0, ϵr)  #w is in unite of meV, ϵr0 is the permeability tensor
    # Rot = [cos(ϕ) sin(ϕ) 0; -sin(ϕ) cos(ϕ) 0; 0 0 -1]  #revised
    Rot = [cos(ϕ) -sin(ϕ) 0; sin(ϕ) cos(ϕ) 0; 0 0 1]
    ϵ = Rot * ϵr * Rot'

    KK = [-q*ϵ[3,1]/ϵ[3,3]  -q*ϵ[3,2]/ϵ[3,3]  0   k0-q^2/(k0*ϵ[3,3]);
          0  0  -k0  0;
         k0*(-ϵ[2,1]+ϵ[2,3]*ϵ[3,1]/ϵ[3,3])  k0*(-ϵ[2,2]+ϵ[2,3]*ϵ[3,2]/ϵ[3,3])+q^2/k0  0  q*ϵ[2,3]/ϵ[3,3];
         k0*(ϵ[1,1]-ϵ[1,3]*ϵ[3,1]/ϵ[3,3])  k0*(ϵ[1,2]-ϵ[1,3]*ϵ[3,2]/ϵ[3,3])  0  -q*ϵ[1,3]/ϵ[3,3] ]

    val, psi = eigen(KK) # val: eigenvalue, psi: eigenvector

    # obtain eigenvector whose eigenvalue's imaginary part is positive
    indx = findall(val -> imag(val)>0, val)

    u = zeros(Complex,4,2) #4*2 matrix
    u[:,1] = psi[:,indx[1]] 
    u[:,2] = psi[:,indx[2]]
    # coefficient matrix
    c2c1 = -(u[2,1]*γ0-u[3,1]*k0)/(u[2,2]*γ0-u[3,2]*k0)
    num_p = (u[4,1]*γ0-u[1,1]*k0) +(u[4,2]*γ0-u[1,2]*k0)*c2c1
    den_p = (u[4,1]*γ0+u[1,1]*k0) +(u[4,2]*γ0+u[1,2]*k0)*c2c1
    r_pp = num_p/den_p
    # r_sp = (1-r_pp)*(u[3,1]+u[3,2]*c2c1)/(u[1,1]+u[1,2]*c2c1)

    # d2d1 = -(u[4,1]*γ0+u[1,1]*k0)/(u[4,2]*γ0+u[1,2]*k0)
    # num_s = (u[2,1]*γ0+u[3,1]*k0) +(u[2,2]*γ0+u[3,2]*k0)*d2d1
    # den_s = (u[2,1]*γ0-u[3,1]*k0) +(u[2,2]*γ0-u[3,2]*k0)*d2d1
    # r_ss = num_s/den_s
    # r_ps = (1-r_ss)*(u[1,1]+u[1,2]*d2d1)/(u[3,1]+u[3,2]*d2d1)

    # RR =[r_ss r_sp; r_ps r_pp]  
    # return RR
    return r_pp
end


#--------------calculate electric current in GPU

function Current_Dirac(II, Nk::Int, Nθ::Int, Nw::Int, Nq::Int, Nϕ::Int, 
                kk, θk, qq, ϕq, ww, FF, η, T1, μ, vF, ħf)

    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    idy = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if idx <= Nk && idy <= Nθ
        nk = idx
        nθ = idy
        k = kk[nk]
        θ = θk[nθ]

        εk = ħf * vF * k      # meV
        fk = 1 / (exp((εk - 1im*η - μ) / T1 ) + 1)

        I_sum = 0.0f0   
        for i = 1:Nq, j = 1:Nϕ
            q = qq[i]
            ϕ = ϕq[j]

            kq = sqrt(k^2 + q^2 + 2*k*q*cos(θ-ϕ))
            vkq_x = 0.5 * vF * (cos(θ) + (k*cos(θ) + q*cos(ϕ)) / kq)
            vkq_y = 0.5 * vF * (sin(θ) + (k*sin(θ) + q*sin(ϕ)) / kq)

            vkqx_vkqq2 = 0.5 * vF * ((k*cos(θ) + q*cos(ϕ)) / kq  - cos(θ)) * (vkq_x*cos(ϕ) + vkq_y*sin(ϕ))^2
            # vkqx_vkqq2 = vkq_x * (vkq_x*cos(ϕ) + vkq_y*sin(ϕ))^2

            εkq = ħf * vF * kq
            fkq = 1 / (exp((εkq + 1im*η - μ) / T1) + 1)

            ε_diff = εk - εkq - 2im*η
            f_diff = fk - fkq
            for m = 1:Nw
                L = imag(f_diff / (ww[m] + ε_diff))    # meV^(-1), the factor meV_to_J is cancelled by 'factor' in FF
                I_sum += vkqx_vkqq2 * L * FF[m, i, j]
            end
        end
        II[nk, nθ] = I_sum
    end
    return
end




#--------------calculate electric current in GPU
function Current_parabolic(II, Nk::Int, Nθ::Int, Nw::Int, Nq::Int, Nϕ::Int, 
                kk, θk, qq, ϕq, ww, FF, η, T1, me, μ, ħf)

    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    idy = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if idx <= Nk && idy <= Nθ
        nk = idx
        nθ = idy
        k = kk[nk]
        θ = θk[nθ]

        εk = ħf^2 * k^2 / (2*me)             # meV
        fk = 1 / (exp((εk - 1im*η - μ) / T1 ) + 1)

        I_sum = 0.0f0
        for i = 1:Nq, j = 1:Nϕ
            q = qq[i]
            ϕ = ϕq[j]

            vkq_x = ħf * (k*cos(θ) + 0.5*q*cos(ϕ)) / me     # m/s
            vkq_y = ħf * (k*sin(θ) + 0.5*q*sin(ϕ)) / me

            vkqq2 = (vkq_x*cos(ϕ) + vkq_y*sin(ϕ))^2

            εkq = ħf^2 * (k^2 + q^2 + 2*k*q*cos(θ-ϕ)) / (2*me)
            fkq = 1 / (exp((εkq + 1im*η - μ) / T1) + 1)

            ε_diff = εk - εkq
            f_diff = fk - fkq
            for m = 1:Nw
                L = imag(f_diff / (ww[m] + ε_diff - 2im*η)) # meV^(-1), the factor meV_to_J is cancelled by 'factor' in FF
                I_sum += vkq_x * L * FF[m, i, j] * vkqq2
            end
        end
        II[nk, nθ] = I_sum
    end
    return
end



# photonic Green's function 
function Green_photon(η, μ, bb, d, T1, T2, ww, qq, ϕq)  
    σz = [1 0; 0 -1]

    Nw = length(ww)
    Nq = length(qq)
    Nϕ = length(ϕq)

    ϵ1, ϵ2, ϵ3 = dielec_InSb(ww, bb)
    σ_arr  = (G0 * μ) ./ (2*η .- 1im*ww)
    N1_arr = 1.0 ./ (exp.(ww ./ T1 ) .- 1.0)
    N2_arr = 1.0 ./ (exp.(ww ./ T2 ) .- 1.0)

    D_ret = zeros(ComplexF64, 2*Nw, 2*Nq, Nϕ)
    D_lss = zeros(ComplexF64, 2*Nw, 2*Nq, Nϕ)

    Threads.@threads for m = 1:Nw 
        w = ww[m]
        k0 = w / ħc
        
        ϵ_InSb = [ϵ1[m] 0 1im*ϵ2[m]; 0 ϵ3[m] 0; -1im*ϵ2[m] 0 ϵ1[m]]

        σ  =  σ_arr[m]
        N1 = N1_arr[m]
        N2 = N2_arr[m]

        @inbounds for i = 1:Nq, j = 1:Nϕ
            q  = qq[i]
            ϕ  = ϕq[j]

            γ0 = abs(q) > abs(k0) ? 1im * sqrt(q^2 - k0^2) : sqrt(k0^2 - q^2) + 1im*1e-4

            YY = μ0 / (2im * γ0)
            V0 = [sin(ϕ)  (γ0 / k0)*cos(ϕ); -cos(ϕ)   (γ0 / k0)*sin(ϕ)]
            VT = transpose(V0)

            XX = exp(2im * γ0 * d)

            R1, TT = reflect_metal(w, γ0, σ)
            R2 = reflect_MO(k0, q, ϕ, γ0, ϵ_InSb)
            D12 = inv(I - R2*R1*XX)
            
            M1 = YY * V0 * σz * TT * D12
            M2 = σz + R2 * XX
            M3 = D12' * TT' * VT
            M4 = D12' * TT' * σz * VT
            invTT = inv(TT)
                
            q > k0 ?
            lss = M1 * ((R2 - R2') * XX * N2 - 2im * M2 * imag(invTT) * (I + σz * R2' * XX) * N1 ) * M3 :   # near-field
            lss = M1 * ((I - R2 * R2') * N2 + 2 * M2 * real(invTT - I) * M2' * N1) * M4    # far-field

            D_lss[2m-1:2m, 2i-1:2i, j] = lss
            D_ret[2m-1:2m, 2i-1:2i, j] = M1 * M2 * VT
        end
    end
    return D_ret, D_lss
end


#------------- Fock self-energy using GPU-------------
function Fock2(F_ret, NE::Int, Nk::Int, Nw::Int, Nq::Int, Nϕ::Int, 
               EE, kk, ww, qq, ϕq, D_ret, D_lss, FD, dGamma, η, me)

    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    idy = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if idx <= NE && idy <= Nk
        ne = idx
        nk = idy

        Ec = EE[ne]
        k = kk[nk]
        θ = (1 - sign(k)) * 0.5f0 * π + 1f-3
        cosθ = cos(θ)
        sinθ = sin(θ)

        Fock_ret_sum = 0.0f0 + 0.0f0im
        @inbounds for i = 1:Nq
            q = qq[i]
            for j = 1:Nϕ
                ϕ = ϕq[j]

                vkq_x = ħf * (2*k*cosθ - q*cos(ϕ)) / (2*me)
                vkq_y = ħf * (2*k*sinθ - q*sin(ϕ)) / (2*me)
                a11 = vkq_x * vkq_x
                a12 = vkq_x * vkq_y
                a22 = vkq_y * vkq_y
                εkq = (ħf * ħf) * (k*k + q*q - 2*k*q*cos(ϕ - θ)) / (2*me)

                for m = 1:Nw
                    g_ret = 1.0f0 / (Ec - ww[m] - εkq + 1im*η)
                    g_lss = -FD[ne, m] * (2im * imag(g_ret))
                    g_grt = g_lss + (2im * imag(g_ret))

                    D11_l = D_lss[2m-1, 2i-1, j]
                    D12_l = D_lss[2m-1, 2i,   j]
                    D21_l = D_lss[2m,   2i-1, j]
                    D22_l = D_lss[2m,   2i,   j]

                    D11_r = D_ret[2m-1, 2i-1, j]
                    D12_r = D_ret[2m-1, 2i,   j]
                    D21_r = D_ret[2m,   2i-1, j]
                    D22_r = D_ret[2m,   2i,   j]

                    D_ls = q * (a11*D11_l + a12*(D12_l + D21_l) + a22*D22_l)
                    D_re = q * (a11*D11_r + a12*(D12_r + D21_r) + a22*D22_r)

                    Fock_ret_sum += g_ret * D_ls + g_grt * D_re
                    # Fock_lss_sum += g_lss * D_ls
                end
            end
        end
        F_ret[ne, nk] = Fock_ret_sum * dGamma
    end
    return
end





