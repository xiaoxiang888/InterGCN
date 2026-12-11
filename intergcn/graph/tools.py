import numpy as np


def edge2mat(link, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in link:
        A[j, i] = 1
    return A


def normalize_adjacency(A):
    """Apply D^(-1/2) A D^(-1/2) with row degrees for one spatial partition."""
    degree = A.sum(axis=1)
    inverse_sqrt = np.zeros_like(degree, dtype=np.result_type(A.dtype, np.float32))
    positive = degree > 0
    inverse_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    return inverse_sqrt[:, None] * A * inverse_sqrt[None, :]


def get_spatial_graph(num_node, self_link, inward, outward):
    """Build the three binary partitions before adding inter-person edges."""
    return np.stack([edge2mat(edges, num_node) for edges in (self_link, inward, outward)])
