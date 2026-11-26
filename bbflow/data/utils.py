# Copyright (c) 2025 Max Planck Institute for Polymer Research
# Licensed under the MIT license.

from pathlib import Path
from typing import List, Tuple, Dict, Any
import torch
import numpy as np
import mdtraj
import os

from mdtraj import Trajectory
from mdtraj.core.topology import Residue
from tqdm.auto import tqdm

from openfold.data.data_transforms import atom37_to_frames
from openfold.utils.rigid_utils import Rigid

from gafl.data.residue_constants import restype_order

# from bbflow.analysis.analyse_bbflow import calc_aligned_rmsf
from bbflow.analysis.analyse_bbflow import _calc_rmsf, _align_tops
import json

class BackboneExtractionError(Exception):
    """Raised when backbone atoms cannot be extracted from a PDB file."""


class MissingBackboneAtomsError(BackboneExtractionError):
    """Raised when one or more protein residues lack N, CA or C."""

    def __init__(self, traj: Trajectory, missing: List[Tuple[Residue, List[str]]]):
        self.traj = traj
        self.missing = missing  # (residue, [missing atom names])
        details_lines = []
        for res, atoms in missing:
            chain_id = getattr(res.chain, "chain_id", None) or str(res.chain.index)
            details_lines.append(f"  chain {chain_id} {res.name}{res.resSeq}: missing {', '.join(atoms)}")
        details = "\n".join(details_lines)
        super().__init__(
            f"{len(missing)} residue(s) in Trajectory lack backbone atoms:\n{details}"
        )


class InvalidResiduesError(BackboneExtractionError):
    """Raised when one or more protein residues are invalid."""

    def __init__(self, traj: Trajectory, invalid: List[Residue]):
        self.traj = traj
        self.invalid = invalid
        details_lines = []
        for res in invalid:
            chain_id = getattr(res.chain, "chain_id", None) or str(res.chain.index)
            details_lines.append(f"  chain {chain_id}: {res.name} #{res.resSeq} (nucleic={res.is_nucleic}; water={res.is_water}; protein={res.is_protein})")
        details = "\n".join(details_lines)
        super().__init__(
            f"{len(invalid)} residue(s) in Trajectory are invalid:\n{details}"
        )


def backbone_to_frames(N_atoms, CA_atoms, C_atoms, resnames):
    seq_numerical = torch.tensor([restype_order[aa] for aa in resnames])
    seq_onehot = torch.nn.functional.one_hot(seq_numerical, 21).float()

    N = len(N_atoms)
    X = torch.zeros(N, 37, 3)
    X[:, 0] = torch.tensor(N_atoms)
    X[:, 1] = torch.tensor(CA_atoms)
    X[:, 2] = torch.tensor(C_atoms)
    X -= torch.mean(torch.tensor(CA_atoms), dim=0)
    aatypes = torch.tensor([restype_order[aa] for aa in resnames]).long()
    atom_mask = torch.zeros((N, 37)).double()
    atom_mask[:, :3] = 1
    protein = {
        "aatype": aatypes,
        "all_atom_positions": X,
        "all_atom_mask": atom_mask,
    }
    frames = atom37_to_frames(protein)
    rigids_0 = Rigid.from_tensor_4x4(frames['rigidgroups_gt_frames'])[:,0]
    trans = rigids_0.get_trans()
    rotmats = rigids_0.get_rots().get_rot_mats()

    return {
        "trans": trans,
        "rotmats": rotmats,
        "seq_onehot": seq_onehot,
    }


def is_valid_residue(res: Residue) -> bool:
    return res.is_protein


def residue_summary(traj: Trajectory) -> Dict[str, List[Residue] | int]:
    residues = traj.topology.residues
    valid_residues = []
    invalid_residues = []
    for res in residues:
        if is_valid_residue(res):
            valid_residues.append(res)
        else:
            invalid_residues.append(res)

    return {
        "n_residues": traj.n_residues,
        "valid": valid_residues,
        "n_valid": len(valid_residues),
        "invalid": invalid_residues,
        "n_invalid": len(invalid_residues),
    }


def pdb_to_backbone(traj: Trajectory) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    backbone_atoms = ("N", "CA", "C")

    if traj.n_atoms == 0:
        raise BackboneExtractionError(f"No atoms found in Trajectory")

    xyz = traj.xyz[0] * 10.0

    residues = [res for res in traj.topology.residues if is_valid_residue(res)]
    if not residues:
        raise BackboneExtractionError(f"No protein residues found in Trajectory")

    indices = {name: [] for name in backbone_atoms}
    seq_codes: List[str] = []
    missing: List[Tuple[Residue, List[str]]] = []

    for res in residues:
        atom_idx = {}
        for atom in res.atoms:
            atom_idx.setdefault(atom.name, atom.index)  # first occurrence wins (altlocs/duplicates)

        absent = [name for name in backbone_atoms if name not in atom_idx]
        if absent:
            missing.append((res, absent))
            continue

        for name in backbone_atoms:
            indices[name].append(atom_idx[name])
        seq_codes.append(res.code)

    if missing:
        raise MissingBackboneAtomsError(traj, missing)

    N_atoms = xyz[indices["N"]]
    CA_atoms = xyz[indices["CA"]]
    C_atoms = xyz[indices["C"]]

    if not all(np.isfinite(arr).all() for arr in (N_atoms, CA_atoms, C_atoms)):
        raise BackboneExtractionError(f"Non-finite backbone coordinates in Trajectory")

    return N_atoms, CA_atoms, C_atoms, np.array(seq_codes)


def frames_from_pdb(pdb_path:Path, raise_invalid=True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Extracts frames from a PDB file.

    Args:
        pdb_path: Path to the PDB file.
        raise_invalid: Raise if any residue is invalid, else filter silently

    Returns:
        Tuple of trans, rotmats, seq_onehot.
    """

    try:
        eq = mdtraj.load_pdb(str(pdb_path), frame=0)
    except Exception as exc:
        raise BackboneExtractionError(f"Could not parse {pdb_path}: {exc}") from exc

    # N_atoms = eq.xyz[0, eq.top.select('name N'), :] * 10
    # CA_atoms = eq.xyz[0, eq.top.select('name CA'), :] * 10
    # C_atoms = eq.xyz[0, eq.top.select('name C'), :] * 10
    # seq = np.array(list("".join(eq.top.to_fasta())))

    # Verify that the PDB file contains only protein residues.
    summary = residue_summary(eq)
    if raise_invalid and summary["n_invalid"] > 0:
        invalid_residues: List[Residue] = summary["invalid"]
        raise InvalidResiduesError(traj=eq, invalid=invalid_residues)

    N_atoms, CA_atoms, C_atoms, seq = pdb_to_backbone(eq)

    chain_ids = np.array([res.chain.index for res in eq.top.residues])

    data = backbone_to_frames(N_atoms, CA_atoms, C_atoms, seq)
    return data["trans"], data["rotmats"], data["seq_onehot"], chain_ids


def get_alphaflow_valid_rmsf(pdb_path, rmsf_file_name, xtc_path, valid_csv):
    # Precompute RMSF for validation proteins for AlphaFlow
    # Used for plotting rmsf-profiles in validation
    af_valid_pdb_folder = os.path.abspath(pdb_path)
    af_valid_rmsf_precomputed_path = os.path.abspath(os.path.join(
        pdb_path, rmsf_file_name
    ))
    if os.path.exists(af_valid_rmsf_precomputed_path):
        with open(af_valid_rmsf_precomputed_path, "r") as f:
            rmsfs = json.load(f)
    else:
        rmsfs = {}
        for i, row in tqdm(valid_csv.iterrows(), total=len(valid_csv), desc="calculate rmsf for alphaflow valid"):
            pdb_name = row['pdb_name']
            af_pdb_name = f"{pdb_name[:4]}_{pdb_name[4]}"
            if not os.path.exists(os.path.join(af_valid_pdb_folder, f"{af_pdb_name}.pdb")):
                af_pdb_name = pdb_name
            ref = mdtraj.load(os.path.join(xtc_path, f"{pdb_name}/{pdb_name}.pdb"))
            af_traj = mdtraj.load(os.path.join(af_valid_pdb_folder, f"{af_pdb_name}.pdb"))
            ref.atom_slice([a.index for a in ref.top.atoms if a.element.symbol != 'H'], True)
            af_traj.atom_slice([a.index for a in af_traj.top.atoms if a.element.symbol != 'H'], True)
            af_traj.atom_slice([a.index for a in af_traj.top.atoms if a.name in ['CA', 'C', 'N', 'O', 'OXT']], True)
            refmask, afmask = _align_tops(ref.top, af_traj.top, True)
            ref.atom_slice(refmask, True)
            af_traj.atom_slice(afmask, True)
            ca_mask = [a.index for a in ref.top.atoms if a.name == 'CA']
            ca_mask_model = [a.index for a in af_traj.top.atoms if a.name == 'CA']
            ref = ref.atom_slice(ca_mask, False)
            af_traj = af_traj.atom_slice(ca_mask_model, False)
            af_traj.superpose(ref)
            rmsf = _calc_rmsf(af_traj, ref, bootstrap=True)
            rmsfs[pdb_name] = {
                "rmsf": rmsf["rmsf"].tolist(),
                "low": rmsf["rmsf_low"].tolist(),
                "high": rmsf["rmsf_high"].tolist(),
            }
        with open(af_valid_rmsf_precomputed_path, "w") as f:
            json.dump(rmsfs, f)

    return rmsfs
