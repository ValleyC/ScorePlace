"""Circuit context shared by geometry, diffusion and timing supervision."""

from copy import copy

import numpy as np
import torch
from scipy import sparse
from torch_geometric.data import Data

from ..placement.legalization import Projector
from .graph import PATH_STATS


def data_edges(g):
    u, v = g.edge_index.numpy()
    net = g.nets.numpy()
    count = np.bincount(net)
    is_clock = np.array(
        [
            x.lower()
            in (
                "iccad_clk",
                "clk",
                "clock",
                "clock_50",
                "wb_clk_i",
                "mrx_clk_pad_i",
                "mtx_clk_pad_i",
                "clk_i",
                "rst",
                "reset",
                "rst_n",
            )
            for x in g.net_names
        ],
        dtype=bool,
    )
    keep = (~is_clock[net]) & (count[net] <= 128) & (u != v)
    return u[keep], v[keep], 1 / np.sqrt(count[net[keep]]), keep


def connection(g, u, v, w):
    """Combine direct macro edges with paths through a shared fixed graph node."""
    M = g.movable.numpy()
    N = len(g.x)
    adj = sparse.csr_matrix((w, (u, v)), shape=(N, N))
    adj = (adj + adj.T) * 0.5
    J = np.setdiff1d(np.arange(N), M)
    cross = adj[M, :][:, J]
    a = adj[M, :][:, M] + cross.multiply(1 / np.maximum(cross.sum(0).A1, 1.0e-12)) @ cross.T
    A = a.toarray()
    np.fill_diagonal(A, 0.0)
    return A / np.maximum(1.0e-8, A.sum(1, keepdims=True)), adj


def make_context(g, u, v, mask):
    """Coalesce parallel data edges. Keep all nodes including ports and cell clusters."""
    edges, inv = np.unique(np.stack([u, v], axis=1), axis=0, return_inverse=True)
    inv = inv.ravel()
    attr = np.zeros((len(edges), 4))
    np.add.at(attr, inv, g.edge_attr.numpy()[mask])
    attr /= np.maximum(1, np.bincount(inv))[:, None]
    h = Data(x=g.x, anchor=g.anchor, fixed=g.fixed, movable=g.movable)
    h.edge_index = torch.tensor(edges.T.copy(), dtype=torch.long)
    h.edge_attr = torch.tensor(attr, dtype=torch.float32)
    return h


class Context:
    """Keep physical coordinates on the CPU and a coalesced graph on the model device."""

    def __init__(self, graph, device):
        self.initializer = None
        self.projection = True
        self.graph = graph
        self.project = Projector(graph)
        u, v, w, mask = data_edges(graph)
        self.links, self.adjacency = connection(graph, u, v, w)
        self.network = make_context(graph, u, v, mask).to(device)

    def start(self, seed):
        if self.initializer is None:
            return self.project.start(seed, self.links)
        from ..diffusion.sampling import sample_pair_member
        from ..placement.spacing import finish

        origin = np.zeros_like(self.project.sizes)
        raw = sample_pair_member(self.initializer, self, origin, seed)
        return finish(self.project, self.project(raw))

    def condition(self, x):
        p = self.project
        ctr = p.origin + (x + 1) * p.span / 2
        margins = np.minimum(ctr - p.sizes / 2 - p.low, p.high - ctr - p.sizes / 2) * 2 / p.span
        direction = self.links @ x - x * self.links.sum(1, keepdims=True)
        return self.network.x.new_tensor(np.c_[x, direction, margins])

    def conditioned_graph(self, paths):
        """Attach net statistics and each node's maximum incident pin weight."""
        edge_weights = paths[self.graph.nets.numpy()]
        nodes = np.zeros(len(self.graph.x))
        for ends in self.graph.edge_index.numpy():
            np.maximum.at(nodes, ends, edge_weights)
        graph = copy(self.network)
        graph.x = graph.x.clone()
        graph.x[:, PATH_STATS] = graph.x.new_tensor([paths.mean(), paths.std()])
        graph.criticality = graph.x.new_tensor(nodes)
        return graph
