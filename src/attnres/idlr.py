"""Block training and inference for Input-Dependent Low-Rank Attention Residuals."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

from ._sources import _MAX_SOURCES, _MAX_WIDTH, supports_source_block
from .routing import RoutingTransform, attnres_routed


@torch.compiler.assume_constant_result
def _is_h100(device_index: int) -> bool:
    """Device properties remain constant for a graph specialized to this CUDA device."""
    return torch.cuda.get_device_name(device_index).startswith("NVIDIA H100")


@torch.compiler.assume_constant_result
def _supports_block_training(device_index: int) -> bool:
    return torch.version.cuda is not None and torch.cuda.get_device_capability(device_index)[0] >= 8


class _ScalarRMSQuery(torch.autograd.Function):
    """Keep the small radial derivative when a scalar scales the entire query."""

    @staticmethod
    def forward(ctx, source, gain, bias, eps):
        x = source * gain[:, None, :]
        if bias is not None:
            x = x + bias[:, None, :]
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        query = x * inv
        ctx.save_for_backward(source, gain, bias, query, inv)
        ctx.eps = eps
        return query

    @staticmethod
    def backward(ctx, grad):
        source, gain, bias, query, inv = ctx.saved_tensors
        dx = inv * (grad - query * (grad * query).mean(-1, keepdim=True))
        dot = (grad * source).sum(-1, keepdim=True)
        # For zero bias, d RMS(a*s) / da is eps*s*inv**3 at every a, including zero.
        radial = ctx.eps * inv * dot
        if bias is not None:
            b = bias[:, None, :]
            radial = (radial + (query*b).mean(-1, keepdim=True)*dot
                      - (query*source).mean(-1, keepdim=True)*(grad*b).sum(-1, keepdim=True))
        da = (inv.square()*radial).sum(1).sum_to_size(gain.shape)
        dz = (dx * gain[:, None, :]).sum(0)
        db = dx.sum(1).sum_to_size(bias.shape) if ctx.needs_input_grad[2] else None
        return dz, da, db, None


@dataclass(frozen=True)
class IDLRRoute:
    """Configure the input, inner affine transform and optional RMS normalization of one side.

    An unspecified source uses the block default for that side. A projection
    maps a full-width source to rank features before applying gain and bias.
    """
    source: Literal["boundary", "latest", "value", "static"] | None = None
    gain: Literal["scalar", "vector"] | None = "scalar"
    bias: bool = True
    rms_norm: bool = True
    project_from: int | None = None

    def __post_init__(self):
        if self.source not in (None, "boundary", "latest", "value", "static"):
            raise ValueError("unknown IDLR route source")
        if self.gain not in (None, "scalar", "vector"):
            raise ValueError("gain must be 'scalar', 'vector' or None")
        if not isinstance(self.bias, bool) or not isinstance(self.rms_norm, bool):
            raise TypeError("bias and rms_norm must be bool")
        if self.project_from is not None:
            if type(self.project_from) is not int or self.project_from < 1:
                raise ValueError("project_from must be a positive input width")
            if self.source == "static":
                raise ValueError("a static query has no source to project")


History = Tensor | list[Tensor] | tuple[Tensor, ...]


def _history_info(history: History):
    if isinstance(history, Tensor):
        if history.ndim < 2 or history.shape[0] == 0:
            raise ValueError("expected nonempty history [S,...,D]")
        return history.shape[0], history[0]
    if not isinstance(history, (list, tuple)) or not history:
        raise ValueError("expected a nonempty list or tuple of source tensors")
    first = history[0]
    if not isinstance(first, Tensor) or not first.ndim:
        raise ValueError("expected full-width source tensors")
    if any(not isinstance(v, Tensor) or v.shape != first.shape or v.device != first.device
           or v.dtype != first.dtype for v in history):
        raise ValueError("source list entries must have the same shape, device and dtype")
    return len(history), first


class IDLRState(NamedTuple):
    """Completed history and the most recent raw sublayer write at a block boundary."""

    history: History
    boundary_write: Tensor

    @classmethod
    def from_embedding(cls, embedding: Tensor, *, storage: Literal["packed", "list"] = "packed") -> IDLRState:
        """Start with one history source and use the embedding as the first boundary."""
        if storage == "list":
            return cls((embedding,), embedding)
        if storage != "packed":
            raise ValueError("storage must be 'packed' or 'list'")
        return cls(embedding.unsqueeze(0), embedding)


class IDLRGroup(NamedTuple):
    queries: Tensor
    mixed: Tensor
    logsumexp: Tensor


class IDLRBlock(nn.Module):
    """Route each sublayer input over completed depth values and the available local writes.

    Boundary queries share the raw write present at group entry. Latest and
    value queries select their inputs as the group advances. Each read has its
    own zero-initialized query gain and bias by default. Set shared_gain or
    shared_bias to tie that parameter within this group. Parameters may also
    be tied across module instances.
    """

    def __init__(self, rank: int, reads: int = 4, *, vector_gain: bool = False,
                 shared_gain: bool = False, shared_bias: bool = False,
                 vector_key_gain: bool = False, eps: float = 1e-6, scale: float = 1.,
                 query: IDLRRoute | None = None, key: IDLRRoute | None = None):
        super().__init__()
        if rank < 1 or reads < 1 or not math.isfinite(eps) or eps <= 0 or not math.isfinite(scale):
            raise ValueError("expected positive rank, reads, and finite eps, and a finite scale")
        self.rank = rank
        self.reads = reads
        self.eps = eps
        self.scale = scale
        self.query = query if query is not None else IDLRRoute(gain="vector" if vector_gain else "scalar")
        self.key = key if key is not None else IDLRRoute(gain="vector" if vector_key_gain else "scalar")
        if not isinstance(self.query, IDLRRoute) or not isinstance(self.key, IDLRRoute):
            raise TypeError("query and key must be IDLRRoute instances")
        if self.key.source not in (None, "value"):
            raise ValueError("block keys use each source's own value; boundary, latest and static are query-only")
        self.query_source = self.query.source or "boundary"
        self._known_queries = self.query_source in ("boundary", "static")
        self._native_prefix = (self.key.project_from is None and self.key.rms_norm
                               and self.key.gain is not None and self.key.bias)
        self.query_gain = (nn.Parameter(torch.empty(1 if shared_gain else reads,
                                                      rank if self.query.gain == "vector" else 1))
                           if self.query.gain is not None and self.query_source != "static" else None)
        self.query_bias = nn.Parameter(torch.empty(1 if shared_bias else reads, rank)) if self.query.bias else None
        self.key_gain = (nn.Parameter(torch.empty((rank,) if self.key.gain == "vector" else ()))
                         if self.key.gain is not None else None)
        self.key_bias = nn.Parameter(torch.empty(rank)) if self.key.bias else None
        self.query_projection = (nn.Parameter(torch.empty(rank, self.query.project_from))
                                 if self.query.project_from is not None else None)
        self.key_projection = (nn.Parameter(torch.empty(rank, self.key.project_from))
                               if self.key.project_from is not None else None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.query_gain is not None:
            nn.init.zeros_(self.query_gain)
        if self.query_bias is not None:
            nn.init.zeros_(self.query_bias)
        if self.key_gain is not None:
            nn.init.ones_(self.key_gain)
        if self.key_bias is not None:
            nn.init.zeros_(self.key_bias)
        for weight in (self.query_projection, self.key_projection):
            if weight is not None:
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

    def _validate_inputs(self, history, boundary_write):
        _, first = _history_info(history)
        width = first.shape[-1]
        if width < self.rank:
            raise ValueError("expected history with D >= rank")
        if self.query_source != "static" and self.query_projection is None and width < 2*self.rank:
            raise ValueError("unprojected dynamic queries require D >= 2*rank")
        for projected_width in (self.query.project_from, self.key.project_from):
            if projected_width is not None and projected_width != width:
                raise ValueError("project_from must equal the full value width")
        if not first.is_cuda or first.dtype != torch.bfloat16:
            raise ValueError("history must use CUDA bfloat16")
        if (boundary_write.shape != first.shape or boundary_write.device != first.device
                or boundary_write.dtype != first.dtype):
            raise ValueError("boundary_write must match the shape, device and dtype of a history value")

    @staticmethod
    def _project(value, weight):
        with torch.autocast(device_type=value.device.type, enabled=False):
            return torch.nn.functional.linear(value.float(), weight.float())

    def _query_features(self, source, site=None):
        n = source.numel() // source.shape[-1]
        bias, gain = self.query_bias, self.query_gain
        if site is not None:
            if bias is not None and bias.shape[0] != 1:
                bias = bias[site:site+1]
            if gain is not None and gain.shape[0] != 1:
                gain = gain[site:site+1]
        if self.query_source == "static":
            x = (bias.float()[:, None, :] if bias is not None else
                 source.new_zeros((1, 1, self.rank), dtype=torch.float32))
        else:
            z = (source[..., -2*self.rank:-self.rank].float() if self.query_projection is None
                 else self._project(source, self.query_projection))
            if (self.query.rms_norm and gain is not None and gain.shape[-1] == 1
                    and torch.is_grad_enabled() and gain.requires_grad):
                return _ScalarRMSQuery.apply(z.reshape(n, self.rank), gain.float(),
                                             bias.float() if bias is not None else None, self.eps)
            x = z.reshape(1, n, self.rank)
            if gain is not None:
                x = gain.float()[:, None, :] * x
            if bias is not None:
                x = x + bias.float()[:, None, :]
        if self.query.rms_norm:
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x.expand(-1, n, -1) if self.query_source == "static" else x

    def _queries(self, history: History, boundary_write: Tensor) -> Tensor:
        self._validate_inputs(history, boundary_write)
        if not self._known_queries:
            raise ValueError("grouped historical reads require boundary or static queries")
        return self._query_features(boundary_write)

    def _key_features(self, values):
        keys = (values[..., -self.rank:].float() if self.key_projection is None
                else self._project(values, self.key_projection))
        if self.key_gain is not None:
            keys = keys * self.key_gain.float()
        if self.key_bias is not None:
            bias = self.key_bias.float()
            keys = keys + (bias if self.key.rms_norm else bias * 0.)
        if self.key.rms_norm:
            keys = keys * torch.rsqrt(keys.square().mean(-1, keepdim=True) + self.eps)
        return keys

    def _prefix_math(self, values, queries):
        with torch.autocast(device_type=queries.device.type, enabled=False):
            if isinstance(values, (list, tuple)):
                scores = torch.stack([(queries * self._key_features(v)).sum(-1) for v in values], -1)
                scores = scores * self.scale
                lse = scores.logsumexp(-1)
                if len(values) == 1 and not self.key.rms_norm:
                    return values[0].float().expand(queries.shape[0], -1, -1), lse
                weights = scores.softmax(-1).unbind(-1)
                mixed = weights[0][..., None] * values[0].float()
                for w, v in zip(weights[1:], values[1:]):
                    mixed = mixed + w[..., None] * v.float()
                return mixed, lse
            keys = self._key_features(values)
            scores = torch.bmm(queries.transpose(0, 1), keys.permute(1, 2, 0)) * self.scale
            if values.shape[0] == 1 and not self.key.rms_norm:
                return values.float().expand(queries.shape[0], -1, -1), scores[..., 0].T
            mixed = torch.bmm(scores.softmax(-1), values.transpose(0, 1).float())
            return mixed.transpose(0, 1), scores.logsumexp(-1).transpose(0, 1)

    def _prefix(self, values, queries):
        if self._native_prefix and (isinstance(values, Tensor) or
                (len(values) <= 16 and all(v.stride() == values[0].stride() for v in values))):
            from ._kernels.idlr_group_inference import infer_group_prefix
            gain = self.key_gain.float().reshape(1, -1)
            stats = [infer_group_prefix(values, batch, gain, self.key_bias.float(), self.eps, self.scale)
                     for batch in queries.split(8, dim=0)]
            if len(stats) == 1:
                return stats[0]
            return torch.cat([m for m, _ in stats]), torch.cat([lse for _, lse in stats])
        return self._prefix_math(values, queries)

    def prepare(self, history: History, boundary_write: Tensor) -> IDLRGroup:
        """Precompute all reads against the history available at group entry.

        history is a packed [S,...,D] tensor or a sequence of [...,D] writes.
        boundary_write is the embedding for group zero
        or the previous group's last raw sublayer output. In block-summary
        mode it can differ from the last completed history value. Only boundary
        and static queries are known early enough for this operation.
        """
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("two-phase reads require eval() and disabled gradients")
        q = self._queries(history, boundary_write)
        s, first = _history_info(history)
        d = first.shape[-1]
        leading = first.shape[:-1]
        flat = (history.reshape(s, -1, d) if isinstance(history, Tensor)
                else tuple(v.reshape(-1, d) for v in history))
        mixed, lse = self._prefix(flat, q)
        def restore(x, tail):
            # Fully tied groups compute a single prefix and share it as a view.
            return x.expand(self.reads,*x.shape[1:]).reshape(self.reads,*leading,*tail)
        return IDLRGroup(restore(q,(self.rank,)),restore(mixed,(d,)),restore(lse,()))

    def read(self, group: IDLRGroup, site: int, *, partial: Tensor | None = None,
             writes: History | None = None) -> Tensor:
        """Read a completed prefix and either one block partial or all new writes."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("two-phase reads require eval() and disabled gradients")
        if not self._known_queries:
            raise ValueError("grouped historical reads require boundary or static queries")
        if not 0 <= site < self.reads:
            raise IndexError("read site is outside this group")
        mixed, lse, q = group.mixed[site], group.logsumexp[site], group.queries[site]
        if site == 0:
            if partial is not None or writes is not None:
                raise ValueError("the first site reads the group-entry history only")
            return mixed.to(torch.bfloat16)
        if (partial is None) == (writes is None):
            raise ValueError("supply a block partial or a stack of this group's individual writes")
        d = mixed.shape[-1]
        q = q.reshape(-1,self.rank)
        if partial is not None:
            if partial.shape != mixed.shape or partial.device != mixed.device or partial.dtype != torch.bfloat16:
                raise ValueError("partial must be a BF16 value matching the historical mix")
            if self._native_prefix:
                from ._kernels.idlr_inference import infer_merge as merge
                return merge(mixed.reshape(-1,d),lse.reshape(-1),partial.reshape(-1,d),q,
                             self.key_gain.float(),self.key_bias.float(),self.eps,self.scale).reshape_as(mixed)
            local_values = partial.reshape(1, -1, d)
        else:
            count, first = _history_info(writes)
            if count != site or first.shape != mixed.shape or first.device != mixed.device or first.dtype != torch.bfloat16:
                raise ValueError("expected BF16 [site,...,D] individual writes made since group entry")
            local_values = (writes.reshape(site, -1, d) if isinstance(writes, Tensor)
                            else tuple(v.reshape(-1, d) for v in writes))
        if self._native_prefix and isinstance(local_values, Tensor):
            from ._kernels.idlr_inference import infer_prefix as prefix
            local, local_lse = prefix(local_values,q,self.key_gain.float(),self.key_bias.float(),self.eps,self.scale)
        else:
            local, local_lse = self._prefix(local_values,q.unsqueeze(0))
            local, local_lse = local[0], local_lse[0]
        # Normalize the historical and newly available mass together.
        weights = torch.stack((lse.reshape(-1),local_lse)).softmax(0)
        result = mixed.reshape(-1,d)*weights[0,:,None] + local*weights[1,:,None]
        return result.reshape_as(mixed).to(torch.bfloat16)

    def step(
        self,
        state: IDLRState,
        sublayers: Sequence[Callable[[Tensor], Tensor]] | nn.ModuleList | nn.Sequential,
        *,
        history_mode: str = "block",
        strategy: str = "auto",
    ) -> IDLRState:
        """Run this group of sublayers and carry its completed history and raw boundary forward."""
        history, boundary_write = self(
            state.history, state.boundary_write, sublayers, history_mode=history_mode, strategy=strategy
        )
        return IDLRState(history, boundary_write)

    def forward(self, history: History, boundary_write: Tensor, sublayers, *,
                history_mode: str = "block", strategy: str = "auto"):
        """Run the sublayers and return (new history, last raw writer output).

        strategy="direct" recomputes each read with attnres_routed.
        Compiled training uses fused block reads for eligible CUDA inputs.
        In inference, strategy="two_phase" batches the historical reads.
        "auto" uses two-phase inference for measured H100 shapes and
        otherwise uses the direct implementation within its supported envelope.
        """
        if len(sublayers) != self.reads or history_mode not in ("block", "full"):
            raise ValueError("expected one sublayer per read and history_mode 'block' or 'full'")
        if strategy not in ("auto", "two_phase", "direct"):
            raise ValueError("strategy must be 'auto', 'two_phase' or 'direct'")
        count, first_value = _history_info(history)
        packed = isinstance(history, Tensor)
        width = first_value.shape[-1]
        contiguous = history.is_contiguous() if packed else all(v.is_contiguous() for v in history)
        block_supported = supports_source_block(width, self.rank, count) and first_value.numel() > 0
        if (torch.compiler.is_compiling() and self.training and torch.is_grad_enabled()
                and self.key_projection is None and strategy != "direct" and history_mode == "block"
                and block_supported and contiguous and first_value.dtype == torch.bfloat16
                and (self.key_gain is None or (self.key_gain.is_contiguous() and self.key_gain.device == first_value.device))
                and (self.key_bias is None or (self.key_bias.is_contiguous() and self.key_bias.device == first_value.device))
                and first_value.is_cuda and _supports_block_training(first_value.device.index)):
            if packed:
                from ._kernels.idlr_block_training import train_block
            else:
                from ._kernels.idlr_block_training import train_source_block as train_block
                history = tuple(history)

            if self._known_queries:
                return train_block(history, self._queries(history, boundary_write), self.key_gain,
                                   self.key_bias, sublayers, self.eps, self.scale, rms_norm=self.key.rms_norm)

            self._validate_inputs(history, boundary_write)
            first = boundary_write if self.query_source == "latest" else history[-1]
            first_query = self._query_features(first, site=0)

            def query_at(site, latest_raw_write, completed_partial):
                source = latest_raw_write if self.query_source == "latest" else completed_partial
                return self._query_features(source, site)[0].contiguous()

            return train_block(history, first_query, self.key_gain, self.key_bias, sublayers,
                               self.eps, self.scale, rms_norm=self.key.rms_norm, query_at=query_at)
        if self.training or torch.is_grad_enabled():
            strategy = "direct"
        elif strategy == "auto":
            extra = min(1, self.reads - 1) if history_mode == "block" else self.reads - 1
            outside_direct = (count + extra > _MAX_SOURCES
                              or width > _MAX_WIDTH or first_value.numel() == 0)
            measured_inference = (
                self._native_prefix and self.query_source == "boundary" and self.query_projection is None
                and self.query.rms_norm and self.query_gain is not None and self.query_bias is not None
                and (self.reads == 4 or (self.reads == 8 and self.query_gain.shape == (8, 64)))
                and self.rank == 64
                and history_mode == "block" and count == 8
                and width == 1024 and first_value.numel() in (1024, 256 * 1024)
                and contiguous and boundary_write.is_contiguous()
                and self.query_bias.shape == (self.reads, 64)
                and self.query_gain.shape[-1] == self.key_gain.numel()
                and (self.query_gain.shape[0] == self.reads or
                     (self.query_gain.shape == (1, 1) and first_value.numel() == 256 * 1024))
                and first_value.is_cuda and _is_h100(first_value.device.index)
            )
            strategy = "two_phase" if self._known_queries and (outside_direct or measured_inference) else "direct"

        if strategy == "direct":
            if self._known_queries:
                queries = self._queries(history, boundary_write).expand(self.reads, -1, -1)
                queries = queries.reshape(self.reads, *first_value.shape[:-1], self.rank)
            else:
                self._validate_inputs(history, boundary_write)
            completed = list(history.unbind(0) if packed else history)
            projected_keys = None
            if self.key_projection is not None and (len(completed) > 1 or self.reads > 1):
                projected_keys = (list(self._project(history, self.key_projection).unbind(0)) if packed else
                                  [self._project(v, self.key_projection) for v in completed])
            bias = self.key_bias if self.key_bias is not None else 0.
            key = RoutingTransform(c=self.key_gain if self.key_gain is not None else 1.,
                                   d=bias if self.key.rms_norm else 0.,
                                   b=0. if self.key.rms_norm else bias, rms_norm=self.key.rms_norm)
            query = RoutingTransform(rms_norm=False)
        else:
            group = self.prepare(history, boundary_write)

        writes = [] if history_mode == "full" else None
        partial = None
        last_write = boundary_write
        for i, layer in enumerate(sublayers):
            if strategy == "direct":
                sources = completed
                if i:
                    sources = completed + ([partial] if writes is None else writes)
                if len(sources) == 1:
                    value = sources[0]
                else:
                    if self._known_queries:
                        q = queries[i]
                    else:
                        source = sources[-1]
                        if self.query_source == "latest":
                            source = last_write
                        q = self._query_features(source, site=i).reshape(*first_value.shape[:-1],self.rank)
                    key_inputs = projected_keys
                    if projected_keys is not None and i:
                        if writes is None:
                            key_inputs = projected_keys + [self._project(partial, self.key_projection)]
                        else:
                            projected_keys.append(self._project(writes[-1], self.key_projection))
                    value = attnres_routed(
                        sources, rank=self.rank, key=key, key_inputs=key_inputs, query=query, query_input=q,
                        eps=self.eps, scale=self.scale, backend="triton")
            elif i == 0 or writes is None:
                value = self.read(group, i, partial=partial)
            else:
                value = self.read(group, i, writes=torch.stack(writes) if packed else writes)
            last_write = layer(value)
            if writes is None:
                partial = last_write if i == 0 else partial + last_write
            else:
                writes.append(last_write)
        if not packed:
            return tuple(history) + ((partial,) if writes is None else tuple(writes)), last_write
        new_values = partial.unsqueeze(0) if writes is None else torch.stack(writes)
        return torch.cat((history, new_values)), last_write
