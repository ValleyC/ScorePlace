"""Disjoint message-passing graphs and independent global attention per layout."""

from itertools import accumulate

import torch


class GraphBatch:
    def __init__(self, graphs, bf16=False):
        self.bf16 = bf16
        lengths = [len(g.x) for g in graphs]
        offsets = list(accumulate(lengths[:-1], initial=0))
        self.x = torch.cat([g.x for g in graphs])
        self.anchor = torch.cat([g.anchor for g in graphs])
        self.fixed = torch.cat([g.fixed for g in graphs])
        self.movable = torch.cat([g.movable + k for g, k in zip(graphs, offsets)])
        self.edge_index = torch.cat([g.edge_index + k for g, k in zip(graphs, offsets)], dim=1)
        self.edge_attr = torch.cat([g.edge_attr for g in graphs])
        if any(hasattr(g, "criticality") for g in graphs):
            self.criticality = torch.cat(
                [g.criticality if hasattr(g, "criticality") else g.x.new_zeros(len(g.x))
                 for g in graphs]
            )

        self.lengths = lengths
        self.owner = torch.cat(
            [torch.full((n,), i, dtype=torch.long, device=self.x.device)
             for i, n in enumerate(lengths)]
        )

    def attend(self, attention, nodes):
        # Share both projections. Run attention only on nodes of the same layout.
        qkv = torch.nn.functional.linear(nodes, attention.in_proj_weight, attention.in_proj_bias)
        qkv = qkv.view(len(nodes), 3, attention.num_heads, attention.head_dim)
        chunks = []
        for graph in qkv.split(self.lengths):
            q, k, v = graph.transpose(0, 2).unbind(1)
            out = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None])
            chunks.append(out[0].transpose(0, 1).flatten(1))
        return attention.out_proj(torch.cat(chunks))


def predict_batch(model, inputs, bf16=False):
    graphs, conditions, noisy, times = zip(*inputs)
    counts = [len(g.movable) for g in graphs]
    batch = GraphBatch(graphs, bf16)
    velocity = model(batch, torch.cat(conditions), torch.cat(noisy), torch.stack(times))
    return velocity.float().split(counts)
