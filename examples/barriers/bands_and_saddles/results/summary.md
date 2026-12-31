# Bands, saddles, their evidence, and first images

All checks passed: **yes**.

## Barriers and their evidence

| process | barrier_eV | symmetric_structure_eV | imaginary_modes | imaginary_meV | descends_to | force_calls |
|---|---|---|---|---|---|---|
| Cu(100) hop | 0.420 | 0.420 | 1 | 7.283 | initial and final | 87 |
| Cu(100) exchange | 1.022 | 1.022 | 1 | 7.064 | initial and final | 157 |
| Cu(211) step hop | 0.231 | 0.231 | 1 | 2.724 | initial and final | 172 |

A dimer search of the Cu(100) hop without a band: 0.420 eV.

## First images

| case | start | finite | sound | longest_bond_ratio | shortest_bond_ratio | closest_contact_ratio | highest_energy_eV |
|---|---|---|---|---|---|---|---|
| whole complex turned by 150° | straight | yes | no | 1.000 | 0.259 | 0.399 | 2460.215 |
| whole complex turned by 150° | IDPP | yes | yes | 1.105 | 0.966 | 1.258 | 4.693 |
| whole complex turned by 150° | graph | yes | yes | 1.000 | 0.987 | 1.438 | 2.39e-28 |
| two methyls turned by 120° | straight | yes | no | 1.000 | 0.576 | 1.458 | 63.051 |
| two methyls turned by 120° | IDPP | yes | yes | 1.017 | 0.958 | 1.430 | 0.547 |
| two methyls turned by 120° | graph | yes | yes | 1.000 | 0.992 | 1.422 | 3.32e-29 |
| two methyls exchanged | straight | yes | no | 1.000 | 0.577 | 0.258 | 417.452 |
| two methyls exchanged | IDPP | no | no | - | - | - | - |
| two methyls exchanged | graph | yes | yes | 1.000 | 0.958 | 0.919 | 5.966 |

Ratios are to the lengths at the two ends, and for contacts to the distance two atoms not bonded should keep.

## Numbering

The complex listed in another order and turned by 100°: joined as listed, a bond grows to 3.9 times its length; numbered by `match_endpoint`, to 1.00.

## Figures

![Left: bands of a copper adatom, the refined saddles, and the minima reached by going down from them to both sides. Right: the vibrational modes at each saddle; exactly one is imaginary (red).](figures/fig1_mep_and_modes.png)

*Left: bands of a copper adatom, the refined saddles, and the minima reached by going down from them to both sides. Right: the vibrational modes at each saddle; exactly one is imaginary (red).*

![First images of Ti(CH3)4 between two placements, before any band is run. 'none': two atoms fall on one point of the straight line that IDPP starts from, and it has no finite images.](figures/fig2_band_start_comparison.png)

*First images of Ti(CH3)4 between two placements, before any band is run. 'none': two atoms fall on one point of the straight line that IDPP starts from, and it has no finite images.*

## Checks

| check | result | what |
|---|---|---|
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.frozen_coupling | INFO | how hard the modes pull on the atoms PHVA holds still |
| vib.translational_invariance | INFO | the acoustic sum rule does not apply to a partial Hessian |
| vib.zero_modes | PASS | the modes at zero energy are the ones symmetry requires |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| barrier.symmetric Cu(100) hop | PASS | Cu(100) hop: the barrier is that of the structure minimized with its symmetry kept |
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.frozen_coupling | INFO | how hard the modes pull on the atoms PHVA holds still |
| vib.translational_invariance | INFO | the acoustic sum rule does not apply to a partial Hessian |
| vib.zero_modes | PASS | the modes at zero energy are the ones symmetry requires |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| barrier.symmetric Cu(100) exchange | PASS | Cu(100) exchange: the barrier is that of the structure minimized with its symmetry kept |
| transition.band_start | PASS | the band's first images are finite, keep atoms apart and bonds whole |
| transition.search_converged | PASS | the search met its own convergence criterion |
| transition.band_interior_maximum | PASS | the highest image lies between the endpoints |
| transition.band_intermediate_minima | PASS | the band has a single barrier |
| transition.refinement_on_band | PASS | refining the climbing image converged near it |
| transition.search_converged | PASS | the search met its own convergence criterion |
| vib.mode_count | PASS | every degree of freedom of the active region has a mode |
| vib.active_region | INFO | which atoms were displaced is part of the result |
| vib.hessian_symmetry | PASS | the measured second derivative is symmetric |
| vib.frozen_coupling | INFO | how hard the modes pull on the atoms PHVA holds still |
| vib.translational_invariance | INFO | the acoustic sum rule does not apply to a partial Hessian |
| vib.zero_modes | WARN | the modes at zero energy are the ones symmetry requires |
| vib.reference_is_stationary | PASS | the structure the Hessian expands about is a minimum |
| transition.stationary_order | PASS | the stationary point is a first-order saddle |
| transition.no_flat_direction | PASS | the saddle is a point, not part of a ridge |
| transition.connects_endpoints | PASS | the saddle joins the endpoints the barrier is quoted between |
| transition.saddle_above_ends | PASS | the saddle is higher than both ends |
| barrier.symmetric Cu(211) step hop | PASS | Cu(211) step hop: the barrier is that of the structure minimized with its symmetry kept |
| barrier.without_band | PASS | Cu(100) hop: a dimer search from a guess finds the same saddle |
| numbering.keeps_bonds | PASS | a complex listed in another order is numbered so that no bond changes |
| start.sound complex_turned | PASS | whole complex turned by 150°: the images from the graph tear and crush no bond |
| start.sound methyls_turned | PASS | two methyls turned by 120°: the images from the graph tear and crush no bond |
| start.sound methyls_exchanged | PASS | two methyls exchanged: the images from the graph tear and crush no bond |
