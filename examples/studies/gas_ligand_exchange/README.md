# A ligand exchange in the gas: one band or a connected path

Mo(NtBu)2(NMe2)2 and cyclopentyl methyl ether (CPME) in the gas. The gas
network to depth 1 (`gas_phase_network`) holds their adduct and the
sigma-bond metatheses between them; `realize_gas_network` relaxes every
molecule of every state alone. For one edge the script then asks whether the
barrier one climbing band gives (`gas_network_bands`, between the complexes
`band_complexes` builds) is the barrier of the step, or whether a route
through intermediates is lower (`connected_path`, ARTn exploration from both
ends), and follows the methyl transfer it finds by eigenvector following.

    python examples/studies/gas_ligand_exchange/run.py build
    python examples/studies/gas_ligand_exchange/run.py network
    python examples/studies/gas_ligand_exchange/run.py band EDGE
    python examples/studies/gas_ligand_exchange/run.py connect EDGE [--explore N]
    python examples/studies/gas_ligand_exchange/run.py coordinate EDGE

Each stage writes to `runs/mo_cpme/` (`runs/mo_cpme_<model>/` with
`--model nano` or `nano-d3`) and the next starts from there; the stages and
their options are in the docstring of `run.py`.

No result is kept here: this study has not been computed again with the present version.

Needs SevenNet (`sevenn`; 7net-omni, or 7net-nano-6.0 with `--model nano`),
RDKit for `build`, and `torch_dftd` for `--model nano-d3`. Every stage is a
calculation of minutes to hours on a CPU.
