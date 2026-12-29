# TPV_metal_calculation

This repository contains the Julia scripts used to calculate the data shown in Figures 2(a), 2(b), and 3 of the following paper.

> D. He and G. Tang, [Transverse Thermophotovoltaics from Nonreciprocal Plasmon Drag in Metal](https://doi.org/10.1103/kl16-bw43), Phys. Rev. Lett. **136**, 176901 (2026).
>
> [Erratum](https://doi.org/10.1103/qq98-z7gq), Phys. Rev. Lett. **137**, 019901 (2026).

## Scripts by figure

| Figure | Julia scripts |
| --- | --- |
| Fig. 2(a) | [`main_photon_flux_factor.jl`](./main_photon_flux_factor.jl) |
| Fig. 2(b) | [`main_electric.jl`](./main_electric.jl) and [`main_vsc_quadgk.jl`](./main_vsc_quadgk.jl) |
| Fig. 3 | [`main_rt_graphene.jl`](./main_rt_graphene.jl) |

## Notes

- The scripts for Fig. 2 share functions defined in [`funct_combine.jl`](./funct_combine.jl).
- `main_electric.jl` requires a CUDA-capable GPU. Adjust `CUDA.device!(2)` to match your GPU setup.
- To save the data for Figs. 2(a) and 3, uncomment the relevant `save` or `writedlm` lines at the end of each script.
