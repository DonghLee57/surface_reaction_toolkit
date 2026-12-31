# A reaction network guided by the roles of atoms

Pt(111) with three hydroxyls and a methoxy that keeps a precursor off; TiCl4
and Al(CH3)3 from the gas. No energy is computed.

<!-- results: fig2_reaction_network; Without and with roles -->
## Result

![Left: the surface from above, by role. Right: the network of TiCl4 on it, states that the symmetry of the surface makes alike drawn once; steps backward are not drawn.](results/figures/fig2_reaction_network.png)

*Left: the surface from above, by role. Right: the network of TiCl4 on it, states that the symmetry of the surface makes alike drawn once; steps backward are not drawn.*

**Without and with roles**

| precursor | roles | states | inhibitor_changed | seconds |
|---|---|---|---|---|
| TiCl4 | without | 376 | 118 | 2.257 |
| TiCl4 | with | 58 | 0 | 0.063 |
| Al(CH3)3 | without | 459 | 107 | 2.096 |
| Al(CH3)3 | with | 74 | 0 | 0.211 |

Without roles the first such step gives the verdict `roles.inhibitor_intact`: **FAIL**, broken: O14-C15; formed: Pt4-C15.

All tables, figures and checks of this run: [results/summary.md](results/summary.md).

<!-- end of results -->

## How it works

1. **State.** A structure is a graph: atoms and bonds. A step breaks and forms at
   most two bonds each; states with the same graph up to like atoms, and up to
   the operations of the slab, are one.
2. **Roles.** `StructureRoles` says what each atom is there for. For a set $P$ of
   protected atoms (substrate, inhibitor, spectator) a step from bonds $B$ to
   $B'$ is allowed only if
   $$\{\,b \in B \,\triangle\, B' : b \cap P \ne \emptyset\,\} = \emptyset .$$
   Such steps are never made, which is quicker than making and dropping them.
3. **What pruning must not do.** The states found with roles must be exactly
   those found without that leave every protected bond alone. The example checks
   both directions: none of the inhibitor's bonds changes, and nothing else is
   lost.
4. **Families.** `BondChange` lists every step; `half_reaction_network` only
   known kinds: adsorption, proton transfer beside the adsorbate, ligand exchange
   that releases HCl.
5. **Build.** Each state's structure is made from its parent's by moving the
   atoms of the step until the bonds are right (`embed_graph`), with protected
   atoms held and in the way. `placement_verdict` says which bonds are still
   wrong, and why. The roles go with each structure.
6. **Check.** `inhibitor_intact` compares the bonds of the inhibitor before and
   after. It fails for a state found without roles and passes for all built here.

## Functions

| Step | Function | Settings |
|---|---|---|
| 2 | `srxnkit.graphs.StructureRoles`, `srxnkit.graphs.AtomRole`, `srxnkit.graphs.attach_roles`, `srxnkit.graphs.read_roles` | |
| 1-4 | `srxnkit.networks.enumerate_network`, `srxnkit.reactions.BondChange` | `srxnkit.networks.EnumerationSettings` |
| 4 | `srxnkit.networks.half_reaction_network` | `srxnkit.networks.HalfReactionSettings` |
| 5 | `srxnkit.geometry.network_structures`, `srxnkit.geometry.embed_graph` | keywords |
| 6 | `srxnkit.validation.role_checks.inhibitor_intact` | |
| drawing | `srxnkit.networks.drawings.paths_html` | the `draw` extra (RDKit) |

## Run

    python examples/networks/half_reaction_with_inhibitor/run.py [--out DIR] [--quick]

`--out` is the folder for the output (default `examples/networks/half_reaction_with_inhibitor/output`),
`--quick` leaves Al(CH3)3 out. It takes about 5 s, or 4 s. The exit code is 0 when every check passed.
The figures need the `plot` extra (matplotlib).

## Reading the output

* `structures/start`, `state_S*`: each with its state, depth, and roles
  (`srxnkit_roles`, read with `read_roles`). They are starting guesses, not minima.
* `fig1_role_pruning`: states, those that take the inhibitor apart, and time.
* `fig2_reaction_network`: the surface by role, and the network of TiCl4.
* `figures/routes.html`: two routes as structural formulas, when RDKit is there.
