The polymer solvation dataset of the paper: put combined_svp_ml_input.xlsx
here. configs/polymer_solvation_paper.yaml reads it from this folder.

One row per polymer-solvent pair: 9,126 pairs, from 351 DPP-based
repeat units in 26 solvents. 21 descriptor columns, computed with ORCA and
Multiwfn: 11 of the polymer repeat unit (names starting Polymer-) and 10 of
the solvent (Solvent-). The target, Total_eV, is the SMD solvation free
energy in eV.

old_dataset_svp_ml_input.xlsx & larger_block_subset_dataset_with_labels.xlsx
contain the smaller-block and larger-block, respectively, datasets
with an additional column, filename, containing each pair's
polymer and solvent labelled identity.
