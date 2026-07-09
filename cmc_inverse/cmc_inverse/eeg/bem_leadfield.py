"""MNE/fsaverage BEM lead-field builder for realistic EEG geometry checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

DEFAULT_64_CHANNELS: tuple[str, ...] = (
    "Fp1",
    "Fpz",
    "Fp2",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "F9",
    "F10",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
    "O1",
    "Oz",
    "O2",
    "Iz",
)

DEFAULT_APARC_LABELS: tuple[str, ...] = (
    "superiorfrontal-lh",
    "superiortemporal-lh",
    "inferiorparietal-lh",
    "lateraloccipital-lh",
    "superiorfrontal-rh",
    "superiortemporal-rh",
    "inferiorparietal-rh",
    "lateraloccipital-rh",
)


@dataclass(frozen=True)
class BemLeadFieldSpec:
    """Specification for one deterministic fsaverage region-level EEG lead field."""

    channel_names: tuple[str, ...] = DEFAULT_64_CHANNELS
    label_names: tuple[str, ...] = DEFAULT_APARC_LABELS
    montage_name: str = "standard_1005"
    subject: str = "fsaverage"
    trans: str = "fsaverage"
    mindist_mm: float = 5.0


def representative_vertex_for_label(
    *,
    label_vertices: NDArray[np.integer],
    label_positions: NDArray[np.floating],
    source_vertices: NDArray[np.integer],
) -> int:
    """Pick the source-space vertex closest to the label coordinate centroid."""

    vertices = np.asarray(label_vertices, dtype=np.int64)
    positions = np.asarray(label_positions, dtype=np.float64)
    source = set(np.asarray(source_vertices, dtype=np.int64).tolist())
    if vertices.ndim != 1:
        raise ValueError(f"label_vertices must be 1-D, got {vertices.shape}")
    if positions.shape != (vertices.size, 3):
        raise ValueError(
            f"label_positions must have shape {(vertices.size, 3)}, got {positions.shape}"
        )
    keep = np.array([int(vertex) in source for vertex in vertices], dtype=bool)
    if not keep.any():
        raise ValueError("label has no vertices in the source space")
    kept_vertices = vertices[keep]
    kept_positions = positions[keep]
    center = positions.mean(axis=0)
    distances = np.linalg.norm(kept_positions - center.reshape(1, 3), axis=1)
    return int(kept_vertices[int(np.argmin(distances))])


def build_fsaverage_bem_lead_field(
    spec: BemLeadFieldSpec,
    *,
    subjects_dir: Path | None = None,
) -> tuple[NDArray[np.float64], dict[str, object]]:
    """Build an unnormalized fsaverage EEG BEM lead field for selected aparc labels."""

    try:
        import mne
        from mne.datasets import fetch_fsaverage
    except ImportError as exc:
        raise RuntimeError(
            "MNE is required for BEM lead fields. Install with `pip install -e .[bem]`."
        ) from exc

    fs_dir = Path(fetch_fsaverage(verbose=True))
    if subjects_dir is None:
        subjects_dir = fs_dir.parent
    src_path = fs_dir / "bem" / "fsaverage-ico-5-src.fif"
    bem_path = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

    info = mne.create_info(list(spec.channel_names), sfreq=1000.0, ch_types="eeg")
    montage = mne.channels.make_standard_montage(spec.montage_name)
    info.set_montage(montage, on_missing="raise")

    fwd = mne.make_forward_solution(
        info,
        trans=spec.trans,
        src=src_path,
        bem=bem_path,
        eeg=True,
        meg=False,
        mindist=float(spec.mindist_mm),
        n_jobs=None,
        verbose=True,
    )
    fixed = mne.convert_forward_solution(
        fwd,
        surf_ori=True,
        force_fixed=True,
        use_cps=True,
        verbose=False,
    )
    gain = np.asarray(fixed["sol"]["data"], dtype=np.float64)
    src = fixed["src"]
    labels = {
        label.name: label
        for label in mne.read_labels_from_annot(
            spec.subject,
            parc="aparc",
            subjects_dir=str(subjects_dir),
            verbose=False,
        )
    }

    selected_columns: list[int] = []
    selected_rows: list[dict[str, object]] = []
    offset_by_hemi = {"lh": 0, "rh": len(src[0]["vertno"])}
    src_by_hemi = {"lh": src[0], "rh": src[1]}
    for label_name in spec.label_names:
        label = labels[label_name]
        hemi = str(label.hemi)
        source_vertices = np.asarray(src_by_hemi[hemi]["vertno"], dtype=np.int64)
        vertex = representative_vertex_for_label(
            label_vertices=np.asarray(label.vertices, dtype=np.int64),
            label_positions=np.asarray(label.pos, dtype=np.float64),
            source_vertices=source_vertices,
        )
        local_index = int(np.where(source_vertices == vertex)[0][0])
        column = offset_by_hemi[hemi] + local_index
        selected_columns.append(column)
        selected_rows.append(
            {"label": label_name, "hemi": hemi, "vertex": int(vertex), "column": int(column)}
        )

    lead_field = gain[:, selected_columns]
    metadata = {
        "subject": spec.subject,
        "trans": spec.trans,
        "src": str(src_path),
        "bem": str(bem_path),
        "montage_name": spec.montage_name,
        "channel_names": list(spec.channel_names),
        "label_names": list(spec.label_names),
        "selected_vertices": selected_rows,
        "common_average_reference": False,
        "n_channels": int(lead_field.shape[0]),
        "n_regions": int(lead_field.shape[1]),
        "frobenius_norm": float(np.linalg.norm(lead_field)),
        "column_norms": np.linalg.norm(lead_field, axis=0).tolist(),
    }
    return lead_field.astype(np.float64, copy=False), metadata
