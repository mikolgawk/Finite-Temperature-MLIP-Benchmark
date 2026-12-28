# Isolated hydrogen reference

Dyna-Mat reads [the stored isolated hydrogen calculation](isolated_atom_H.extxyz)
for static hydrogen energy errors. Running the benchmark requires no
Quantum ESPRESSO installation or pseudopotential download.

## Repeating the electronic structure calculation

The `H_E0.in` files use Lorenzo Paulatto's PBE PAW hydrogen pseudopotential
from [PSlibrary, listed by Quantum ESPRESSO](https://pseudopotentials.quantum-espresso.org/legacy_tables/ps-library/h).
The Dyna-Mat source ZIP omits this third-party file. To repeat one of these
calculations, obtain [H.pbe-kjpaw_psl.1.0.0.UPF](https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-kjpaw_psl.1.0.0.UPF)
and put it alongside the chosen `H_E0.in` file. The input sets `pseudo_dir`
to the working directory.

The upstream download checked for this release has SHA-256
`dd48be99c7a91c4163ed123cdac938af189a9f62f382c41e3f664d00a586839d`.
The copy in the submission snapshot has Windows line endings and no
final newline. All 3,841 lines match after splitting at line endings.
