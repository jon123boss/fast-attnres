"""Compare full-width Block AttnRes and affine IDLR on the same BF16 language model.

Run from the checkout with an installed candidate wheel. Pass the v2.1.0 checkout
as --baseline to load its native source-list kernels. Each replay restores the
same parameters and initial AdamW state before its first timing event.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import attnres as package
from attnres import IDLRBlock, IDLRRoute, IDLRState, attnres
from benchmarks.bf16_model import Config, _Block
from benchmarks.statistics import paired_ratio_bootstrap


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def use_baseline(checkout):
    from attnres._kernels import fla_full_sources as native

    source = checkout / "src" / "attnres"
    installed = Path(package.__file__).parent
    for name in ("api.py", "_sources.py", "_kernels/fixed_tail_sources.py"):
        if digest(source / name) != digest(installed / name):
            raise RuntimeError(f"Source-list adapter differs from the baseline in {name}")
    path = source / "_kernels/fla_full_sources.py"
    spec = importlib.util.spec_from_file_location("attnres._kernels.idlr_benchmark_baseline", path)
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    native.forward, native.backward = original.forward, original.backward
    native._should_save_mixed = original._should_save_mixed
    return digest(path)


def legacy_group(history, boundary, writers, query, scale, history_mode):
    completed = history
    partial = None
    for site, write in enumerate(writers):
        sources = (*completed, partial) if partial is not None else completed
        value = sources[0] if len(sources) == 1 else attnres(sources, query[site], eps=1e-6, scale=scale)
        boundary = write(value)
        if history_mode == "full":
            completed = (*completed, boundary)
        else:
            partial = boundary if site == 0 else partial + boundary
    if partial is not None:
        completed = (*completed, partial)
    return completed, boundary


def idlr_group(history, boundary, writers, router, scale, history_mode):
    return router.step(IDLRState(history, boundary), writers, history_mode=history_mode)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reads", type=int, choices=(4, 8), required=True)
    parser.add_argument("--idlr-storage", choices=("list", "packed"), default="list")
    parser.add_argument("--timing", choices=("graph", "host"), default="graph",
                        help="warm CUDA graph or synchronized wall time with Python launching the groups")
    parser.add_argument("--history", choices=("block", "full"), default="block")
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--baseline-route", choices=("static", "plain-idlr", "plain-key"), default="static",
                        help="plain-idlr isolates both learned transforms; plain-key isolates the learned key transform")
    parser.add_argument("--baseline-rank", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=94571)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def run(args, before_timing=lambda: None, after_timing=lambda: None):
    baseline_hash = use_baseline(args.baseline)
    harness_hash = digest(Path(__file__))
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    width, reads, rank = args.width, args.reads, args.rank
    groups, remainder = divmod(2 * args.layers, reads)
    if remainder or not 1 <= rank <= width // 2 or not 1 <= args.baseline_rank <= width:
        raise ValueError("incompatible layers, widths or group size")
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 2 * groups + 4)
    config = Config(width=width, layers=args.layers, heads=width // 64, context=args.tokens,
                    vocab=32768, ffn=(8 * width // 3 + 127) // 128 * 128)
    layers = nn.ModuleList(_Block(config) for _ in range(args.layers)).cuda()
    all_writers = [write for layer in layers for write in (layer.attention, layer.mlp_forward)]
    writers = [tuple(all_writers[i:i + reads]) for i in range(0, len(all_writers), reads)]
    typ = dict(device="cuda", dtype=torch.bfloat16)
    embedding = nn.Embedding(config.vocab, width, **typ)
    head = nn.Linear(width, config.vocab, bias=False, **typ)
    tokens = torch.randint(config.vocab, (args.batch, args.tokens + 1), device="cuda")
    inputs, targets = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    final_query = nn.Parameter(F.rms_norm(torch.randn(width, device="cuda"), (width,), eps=1e-6).bfloat16())
    common = (embedding.weight, head.weight, final_query, *layers.parameters())
    if args.baseline_route == "static":
        control_rank = args.baseline_rank
        control = nn.ParameterList(
            nn.Parameter(F.rms_norm(torch.randn(reads, control_rank, device="cuda"), (control_rank,),
                                    eps=1e-6).bfloat16()) for _ in writers
        )
        control_group = legacy_group
    else:
        control_rank = rank
        plain = IDLRRoute(gain=None, bias=False)
        query = IDLRRoute(gain="vector") if args.baseline_route == "plain-key" else plain
        control = nn.ModuleList(IDLRBlock(rank, reads, query=query, key=plain, scale=rank ** -.5)
                                for _ in writers).cuda()
        control_group = idlr_group
    affine = IDLRRoute(gain="vector", bias=True, rms_norm=True)
    dynamic = nn.ModuleList(
        IDLRBlock(rank, reads, query=affine, key=affine, scale=rank ** -.5) for _ in writers
    ).cuda()
    with torch.no_grad():
        for index, router in enumerate(dynamic):
            if args.baseline_route == "plain-idlr":
                router.query_gain.fill_(1.)
                router.query_bias.zero_()
            elif args.baseline_route == "plain-key":
                router.query_gain.normal_(0, .15)
                control[index].query_gain.copy_(router.query_gain)
                control[index].query_bias.copy_(router.query_bias)
            else:
                router.query_gain.normal_(0, .15)
                router.key_gain.uniform_(.9, 1.1)
                router.key_bias.normal_(0, .02)
    common_initial = [p.detach().clone() for p in common]
    lookup = torch.compile(F.embedding, fullgraph=True, dynamic=False)

    @torch.compile(fullgraph=True, dynamic=False)
    def loss_fn(history, query, weight, target):
        sources = tuple(history.unbind()) if isinstance(history, torch.Tensor) else history
        hidden = attnres(sources, query, scale=width ** -.5, eps=1e-6)
        logits = F.linear(F.rms_norm(hidden, (width,), eps=1e-6), weight)
        return F.cross_entropy(logits.flatten(0, 1).float(), target.flatten())

    def capture(group, banks, scale):
        call = torch.compile(group, fullgraph=True, dynamic=False,
                             options={"emulate_precision_casts": True})
        routing = tuple(banks.parameters())
        params = common + routing
        initial = common_initial + [p.detach().clone() for p in routing]
        optimizer = torch.optim.AdamW(params, lr=2e-4, betas=(.9, .95), weight_decay=.1,
                                      fused=True, capturable=True)

        def restore():
            with torch.no_grad():
                torch._foreach_copy_(params, initial)
                for name in ("step", "exp_avg", "exp_avg_sq"):
                    buffers = [state[name] for state in optimizer.state.values()]
                    if buffers:
                        torch._foreach_zero_(buffers)

        def gradients():
            boundary = lookup(inputs, embedding.weight)
            history = ((boundary,) if group is legacy_group or args.idlr_storage == "list"
                       else boundary.unsqueeze(0))
            for sublayers, bank in zip(writers, banks):
                history, boundary = call(history, boundary, sublayers, bank, scale, args.history)
            loss = loss_fn(history, final_query, head.weight, targets)
            grads = torch.autograd.grad(loss, params)
            for p, grad in zip(params, grads):
                p.grad = grad
            return loss, grads

        for _ in range(2):
            restore()
            gradients()
            optimizer.step()
        if args.timing == "graph":
            graph = torch.cuda.CUDAGraph()
            start, backward, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)]
            for event in (start, backward, end):
                event.record(stream)
            stream.synchronize()
            restore()
            with torch.cuda.graph(graph, stream=stream):
                start.record(stream)
                loss, grads = gradients()
                backward.record(stream)
                optimizer.step()
                end.record(stream)
            restore()
            graph.replay()

            def measure():
                restore()
                graph.replay()
                end.synchronize()
                return start.elapsed_time(backward), start.elapsed_time(end)
        else:
            start = torch.cuda.Event(enable_timing=True)
            backward = torch.cuda.Event(enable_timing=True)
            restore()
            loss, grads = gradients()
            optimizer.step()

            def measure():
                restore()
                stream.synchronize()
                host_start = time.perf_counter_ns()
                start.record(stream)
                outputs = gradients()
                backward.record(stream)
                optimizer.step()
                stream.synchronize()
                wall_ms = (time.perf_counter_ns() - host_start) / 1e6
                del outputs
                return start.elapsed_time(backward), wall_ms

        stream.synchronize()
        if not loss.isfinite() or not all(grad.isfinite().all() for grad in grads):
            raise RuntimeError("nonfinite training result")
        if any(state["step"].item() != 1 for state in optimizer.state.values()):
            raise RuntimeError("incomplete AdamW update")
        loss_value = loss.item()

        print(group.__name__, loss_value, len(params), flush=True)
        return measure, (loss, grads, optimizer), loss_value, len(params)

    arms = [capture(control_group, control, control_rank ** -.5),
            capture(idlr_group, dynamic, rank ** -.5)]
    rng = random.Random(args.seed)
    times = {"forward_backward": [[], []], "optimizer_step": [[], []]}
    before_timing()
    try:
        for _ in range(args.rounds):
            order = [0, 1]
            rng.shuffle(order)
            for index in order:
                backward, step = arms[index][0]()
                times["forward_backward"][index].append(backward)
                times["optimizer_step"][index].append(step)
    finally:
        after_timing()
    results = {metric: {"median_ms": list(map(statistics.median, pair)),
                        "paired": paired_ratio_bootstrap(*pair, seed=args.seed), "samples_ms": pair}
               for metric, pair in times.items()}
    runtime = Path(package.__file__).parent
    hashes = {name: digest(runtime / name) for name in ("idlr.py", "_kernels/idlr_block_training.py",
                                                        "_kernels/routed.py")}
    payload = dict(baseline_kernel_sha256=baseline_hash, version=package.__version__,
                   idlr_source_sha256=hashes,
                   harness_sha256=harness_hash, terminal_read="shared full-width static query",
                   timing=args.timing, baseline_route=args.baseline_route,
                   baseline_storage="native source tuple" if control_group is legacy_group else args.idlr_storage,
                   idlr_storage=args.idlr_storage,
                   gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), reads=reads,
                   history=args.history, baseline_rank=control_rank, idlr_rank=rank, layers=args.layers, width=width,
                   tokens=args.tokens, batch=args.batch, vocab=config.vocab, ffn=config.ffn,
                   scale="1/sqrt(routing width)", seed=args.seed, dtype="bfloat16",
                   losses=[arm[2] for arm in arms], parameter_tensors=[arm[3] for arm in arms],
                   finite_gradients=True, adamw_steps_per_replay=1, results=results)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print({k: v["median_ms"] for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    run(parse_args())
