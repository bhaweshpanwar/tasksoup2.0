from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ALL_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class SliceSpec:
    start: int
    end: int
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scale: float
    rank: int


@dataclass
class LayerBatchPlan:
    use_bmm: bool
    group_count: int
    rows_per_group: int
    bmm_slices: Optional[List[SliceSpec]]
    parts: List[Tuple[int, int, Optional[SliceSpec]]]
    has_any: bool


class BatchContext:
    def __init__(self) -> None:
        self.layer_plans: Dict[str, LayerBatchPlan] = {}

    def clear(self) -> None:
        self.layer_plans.clear()


class MultiLoraLinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        layer_key: str,
        target_name: str,
        ctx: BatchContext,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.layer_key = layer_key
        self.target_name = target_name
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.ctx = ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_layer(x)
        plan = self.ctx.layer_plans.get(self.layer_key)
        if plan is None or not plan.has_any:
            return y
        if plan.use_bmm and plan.bmm_slices is not None:
            k = plan.group_count
            m = plan.rows_per_group
            b = x.shape[0]
            seq_len = x.shape[1]
            a_stack = torch.stack(
                [s.lora_a.to(x.dtype).t() for s in plan.bmm_slices], dim=0
            )
            b_stack = torch.stack(
                [s.lora_b.to(x.dtype).t() for s in plan.bmm_slices], dim=0
            )
            scales = torch.tensor(
                [s.scale for s in plan.bmm_slices], device=x.device, dtype=x.dtype
            ).view(k, 1, 1)
            x_k = x.reshape(k, m * seq_len, self.in_features)
            delta = torch.bmm(torch.bmm(x_k, a_stack), b_stack) * scales
            return y + delta.reshape(b, seq_len, self.out_features)
        if len(plan.parts) == 1:
            _, _, spec = plan.parts[0]
            if spec is None:
                return y
            h = F.linear(x, spec.lora_a.to(x.dtype))
            d = F.linear(h, spec.lora_b.to(x.dtype))
            return y + d * spec.scale
        mid_shape = x.shape[1:-1]
        chunks = []
        for start, end, spec in plan.parts:
            if spec is None:
                chunks.append(
                    x.new_zeros((end - start, *mid_shape, self.out_features))
                )
            else:
                xs = x[start:end]
                h = F.linear(xs, spec.lora_a.to(x.dtype))
                d = F.linear(h, spec.lora_b.to(x.dtype))
                chunks.append(d * spec.scale)
        return y + torch.cat(chunks, dim=0)


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_multilora(
    model: nn.Module, ctx: BatchContext
) -> Tuple[Dict[str, MultiLoraLinear], Dict[str, Tuple[int, int]]]:
    for param in model.parameters():
        param.requires_grad_(False)
    target_set = set(ALL_TARGETS)
    layers: Dict[str, MultiLoraLinear] = {}
    shapes: Dict[str, Tuple[int, int]] = {}
    to_replace: List[Tuple[str, str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in target_set:
                to_replace.append((name, leaf, mod))
    for name, leaf, mod in to_replace:
        wrapper = MultiLoraLinear(mod, name, leaf, ctx)
        _set_submodule(model, name, wrapper)
        layers[name] = wrapper
        shapes[name] = (mod.in_features, mod.out_features)
    return layers, shapes


def build_batch_context(
    ctx: BatchContext,
    layer_shapes: Dict[str, Tuple[int, int]],
    entries: List[Tuple[int, int, Dict[str, Tuple[torch.Tensor, torch.Tensor]], float, int]],
) -> None:
    ctx.clear()
    for layer_key in layer_shapes:
        parts: List[Tuple[int, int, Optional[SliceSpec]]] = []
        bmm_slices: List[SliceSpec] = []
        has_any = False
        all_have = True
        first_rows: Optional[int] = None
        first_rank: Optional[int] = None
        can_bmm = len(entries) >= 2
        for start, end, weights, scale, rank in entries:
            pair = weights.get(layer_key)
            if pair is None:
                parts.append((start, end, None))
                all_have = False
                can_bmm = False
            else:
                has_any = True
                spec = SliceSpec(
                    start=start,
                    end=end,
                    lora_a=pair[0],
                    lora_b=pair[1],
                    scale=scale,
                    rank=rank,
                )
                parts.append((start, end, spec))
                bmm_slices.append(spec)
                rows = end - start
                if first_rows is None:
                    first_rows = rows
                    first_rank = rank
                elif rows != first_rows or rank != first_rank:
                    can_bmm = False
        use_bmm = can_bmm and all_have and first_rows is not None
        ctx.layer_plans[layer_key] = LayerBatchPlan(
            use_bmm=use_bmm,
            group_count=len(entries) if use_bmm else 0,
            rows_per_group=first_rows or 0,
            bmm_slices=bmm_slices if use_bmm else None,
            parts=parts,
            has_any=has_any,
        )


def compute_chunked_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    row_weights: torch.Tensor,
    chunk_tokens: int = 512,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    b, l_minus_1 = shift_labels.shape
    device = hidden_states.device
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    row_loss_sum = torch.zeros(b, device=device, dtype=torch.float32)
    row_token_cnt = torch.zeros(b, device=device, dtype=torch.long)
    if n_valid == 0 or not hidden_states.requires_grad:
        return None, row_loss_sum, row_token_cnt
    row_ids = (
        torch.arange(b, device=device)
        .unsqueeze(1)
        .expand(b, l_minus_1)[valid_mask]
    )
    valid_h = shift_hidden[valid_mask]
    valid_y = shift_labels[valid_mask]
    valid_w = row_weights[row_ids]
    ce_cache: Dict[int, torch.Tensor] = {}
    total_weighted: Optional[torch.Tensor] = None
    for idx, start in enumerate(range(0, n_valid, chunk_tokens)):
        end = min(start + chunk_tokens, n_valid)
        h_c = valid_h[start:end]
        y_c = valid_y[start:end]
        w_c = valid_w[start:end]

        def _chunk_fn(
            h_in: torch.Tensor,
            y_in: torch.Tensor,
            w_in: torch.Tensor,
            _idx: int = idx,
        ) -> torch.Tensor:
            logits = F.linear(h_in, lm_head_weight).float()
            ce = F.cross_entropy(logits, y_in, reduction="none")
            if _idx not in ce_cache:
                ce_cache[_idx] = ce.detach()
            return (ce * w_in).sum()

        part = checkpoint(_chunk_fn, h_c, y_c, w_c, use_reentrant=False)
        total_weighted = part if total_weighted is None else (total_weighted + part)
    ce_all = torch.cat([ce_cache[i] for i in range(len(ce_cache))], dim=0)
    row_loss_sum.index_add_(0, row_ids, ce_all)
    row_token_cnt = torch.bincount(row_ids, minlength=b)
    return total_weighted, row_loss_sum, row_token_cnt
