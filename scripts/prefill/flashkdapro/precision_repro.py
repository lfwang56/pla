#!/usr/bin/env python3
# Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce passive-carry precision with an independent CPU FP64 oracle.

Examples:
  python scripts/prefill/flashkdapro/precision_repro.py --case radix --cp 0
  python scripts/prefill/flashkdapro/precision_repro.py --case real-gate --cp 2

The real-gate case repeats the repository's 14-token Kimi-K3 fixture in order;
Q/K/V and initial state isolate its weakly decaying head 6 / key channel 63.
BF16 residency is experimental: diagnostic results do not certify other inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from pla.prefill.flashkdapro import flashkda_fwd

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/kimi_k3_layer0_tp8_rank0_gate_14x12.pt"
FIXTURE_SHA256 = "87dc7c462606cd1711d5c29e63b6bba11cead733a8e6c6bca56bd03db1981ab9"
D = 128


def relative_l2(actual, expected):
    return float((actual.cpu().double() - expected).norm()
                 / expected.norm().clamp_min(1e-30))


def run_case(kind, resident, tokens=16384, cp="0"):
    os.environ["PLA_FLASHKDA_CP"] = cp
    prefix = 64 if kind == "radix" else 0
    total = prefix + tokens
    heads, active, channel = (1, 0, 0) if prefix else (12, 6, 63)
    q = torch.zeros(total, heads, D, dtype=torch.bfloat16)
    q[:, active, channel] = 1
    basis = torch.ones(1, 1)
    while basis.size(0) < D:
        basis = torch.cat((torch.cat((basis, basis), 1),
                           torch.cat((basis, -basis), 1)), 0)
    keys = basis[torch.arange(total) % D].clone()
    keys[:, channel] = 0
    k = keys[:, None].expand(-1, heads, -1).to(torch.bfloat16).contiguous()
    if prefix:
        k[:prefix].zero_()
        k[:prefix, :, 1] = 1
        g = torch.full_like(q, -11.5)
        beta = torch.zeros(total, heads, dtype=torch.bfloat16)
        alog, bias = torch.zeros(heads), torch.zeros(heads, D)
    else:
        assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
        fixture = torch.load(FIXTURE, map_location="cpu", weights_only=True)
        order = torch.arange(total) % fixture["g"].size(0)
        g, beta = fixture["g"][order], fixture["beta"][order]
        alog, bias = fixture["A_log"], fixture["dt_bias"]
    # V and S@K are exactly zero, so rank-one updates vanish. FP64 sequential
    # decay is independent of PLA's normalization, chunking and repair code.
    log_decay = -5. * torch.sigmoid(alog[active].double().exp()
        * (g[:, active, channel].double() + bias[active, channel].double()))
    trajectory = log_decay.cumsum(0).exp()
    expected_out = torch.zeros(tokens, heads, D, dtype=torch.float64)
    expected_out[:, active, 0] = trajectory[prefix:] / (D * (1 + 1e-6))**.5
    expected_state = torch.zeros(1, heads, D, D, dtype=torch.float64)
    expected_state[0, active, 0, channel] = trajectory[-1]
    initial = torch.zeros(1, heads, D, D, device="cuda")
    initial[0, active, 0, channel] = 1
    q, k, g, beta, alog, bias = [x.cuda() for x in (q, k, g, beta, alog, bias)]
    v = torch.zeros_like(q)

    def call(start, state, tracking=False):
        output, final = torch.empty_like(v[start:]), torch.empty_like(initial)
        checkpoint = torch.empty_like(initial)
        kwargs = dict(initial_state=state, final_state=final, state_accum_dtype=resident,
                      cu_seqlens=torch.tensor([0, total - start], device="cuda", dtype=torch.int32),
                      raw_cu_seqlens=(0, total - start))
        if tracking:
            kwargs.update(track_state=checkpoint,
                          track_chunk_idx=torch.tensor([1], device="cuda", dtype=torch.int32))
        flashkda_fwd(q[start:], k[start:], v[start:], g[start:], beta[start:],
                    alog, bias, output, **kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            flashkda_fwd(q[start:], k[start:], v[start:], g[start:], beta[start:],
                        alog, bias, output, **kwargs)
        graph.replay()
        torch.cuda.synchronize()
        return output, final, checkpoint

    paths = [("cold_plain", *call(0, initial)[:2])]
    if prefix:
        output, final, checkpoint = call(0, initial, tracking=True)
        paths.append(("cold_tracking", output, final))
        torch.testing.assert_close(checkpoint[0, active, 0, channel].cpu().double(),
                                   trajectory[prefix - 1], atol=2e-5, rtol=2e-3)
        paths.append(("checkpoint_resume", *call(prefix, checkpoint)[:2]))
    rows = []
    for path, output, final in paths:
        output = output[-tokens:]
        rows.append(dict(case=kind, resident=str(resident), experimental=resident is torch.bfloat16,
                         path=path, cp=cp, tokens=tokens,
                         output_relative_l2=relative_l2(output, expected_out),
                         state_relative_l2=relative_l2(final, expected_state),
                         final=float(final[0, active, 0, channel]),
                         final_reference=float(trajectory[-1])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("radix", "real-gate", "all"), default="all")
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--cp", choices=("0", "2", "auto"), default="0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tokens < 16:
        parser.error("--tokens must be at least 16")
    rows = []
    for kind in (("radix", "real-gate") if args.case == "all" else (args.case,)):
        for resident in (torch.float32, torch.bfloat16):
            rows.extend(run_case(kind, resident, args.tokens, args.cp))
    for row in rows:
        print(json.dumps(row), flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    assert all(row["output_relative_l2"] < .025 and row["state_relative_l2"] < .025
               for row in rows if not row["experimental"]), "FP32 precision regression"


if __name__ == "__main__":
    main()
