# TPV_metal_calculation

This repository contains the Julia scripts used to calculate the data shown in Figures 2(a), 2(b), and 3 of the paper *Transverse thermophotovoltaics from nonreciprocal plasmon drag in metal*.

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
