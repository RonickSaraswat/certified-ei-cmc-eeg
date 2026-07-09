import numpy as np

from cmc_inverse.eeg.bem_leadfield import representative_vertex_for_label


def test_representative_vertex_for_label_uses_label_center_inside_source_space() -> None:
    label_vertices = np.array([10, 11, 12], dtype=np.int64)
    label_positions = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    source_vertices = np.array([10, 12], dtype=np.int64)

    vertex = representative_vertex_for_label(
        label_vertices=label_vertices,
        label_positions=label_positions,
        source_vertices=source_vertices,
    )

    assert vertex == 12
