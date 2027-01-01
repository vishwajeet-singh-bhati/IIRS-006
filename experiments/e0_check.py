"""E0. Does this computer give the same numbers as the first tests? About 2 minutes, no graphics card needed.

1  strip-by-strip operation gives the same result as all strips at once, and the network does not look further ahead than allowed
2  the CCSDS 123 size counter loses nothing
3  the linear stage reaches the expected PSNR on two scenes
4  the fast attention for graphics cards gives the same result as the plain one
"""
import numpy as np
import torch
from iirs import metrics, report
from iirs.ccsds import encode, decode
from iirs.evaluate import bands
from iirs.layers import Attention, Good
from iirs.networks import Options, build, example, to_strips, cell_strips
from iirs.prepare import test_case
from iirs.training import device, precision

EXPECTED = {("potsdam", "normal"): 44.60, ("potsdam", "dark"): 38.48, ("indian_pines", "normal"): 38.80, ("indian_pines", "dark"): 34.20}


def streaming(o):
    torch.manual_seed(0)
    net = build(o).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)                           # a new network gives almost zero everywhere, so shake it
        h, w, g = 72, 136, 9
        raw = torch.cat([torch.randn(1, h, w, 24) * 3, (torch.rand(1, h, w, 1) < 0.05) * 0.1], -1)
        strength, tokens, ok, wave = torch.rand(1, 12) * 20 + 1, torch.randn(1, h // 8, w // 8, g, 16), torch.ones(1, h // 8, w // 8, g), torch.linspace(450, 2300, g)[None]
        cut = lambda r, t: (to_strips(r), strength, cell_strips(t), cell_strips(ok), wave)
        x = cut(raw, tokens)
        whole, memory = net(*x), {}
        steps = torch.cat([net(x[0][:, i:i + 1], strength, x[2][:, i:i + 1], x[3][:, i:i + 1], wave, memory) for i in range(x[0].shape[1])], 1)
        k = 3                                                            # change everything that comes after the look-ahead lines of strip k
        raw2, tokens2 = raw.clone(), tokens.clone()
        raw2[:, 8 * k + 8 + o.ahead:] += 5; tokens2[:, k + 1 + (o.ahead == 8):] += 5
        other = net(*cut(raw2, tokens2))
    return float((whole - steps).abs().max()), float((whole - other)[:, :8 * k + 8].abs().max())


def two_ways(o):
    """The same input through the plain and the fast attention: difference of the results and of the gradients."""
    torch.manual_seed(0)
    net, results, slopes, usual = build(o).to(device()).eval(), [], [], Attention.fused
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    x = list(example(o, width=128, strips=4, device=device()))
    x[3] = x[3] * (torch.rand_like(x[3]) > 0.2)                          # some band groups without good pixels
    for Attention.fused in (False, True):
        net.zero_grad()
        y = net(*x)
        y.square().mean().backward()
        results.append(y.detach()); slopes.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
    note = "" if Attention.fused else ", but only because the plain version had to be used"
    if device() == "cuda" and Attention.fused:                           # is the program that does not store the weights really used?
        from torch.nn.attention import SDPBackend, sdpa_kernel
        try:
            with torch.no_grad(), precision(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                net(*x)
            note = ", without storing the weights" if Attention.fused else ", but PyTorch stores the weights here, so it will not be faster"
        except RuntimeError as e:
            note = f", but PyTorch stores the weights here ({str(e).splitlines()[0]})"
    Attention.fused = usual
    return float((results[0] - results[1]).abs().max()), float((slopes[0] - slopes[1]).abs().max() / slopes[0].abs().max()), note


def clear_preferences(channels=32, heads=2):
    """Trained networks can have very clear preferences. Here the agreement of a query with a token is made so strong (about +-60) that tokens without
    any good pixel would often be chosen, if they were not fully excluded."""
    torch.manual_seed(0)
    a, usual, results = Attention(channels, heads).to(device()), Attention.fused, []
    ask, tokens = torch.randn(200, 16, channels, device=device()), torch.randn(200, 20, channels, device=device())
    good = Good((torch.rand(200, 20, device=device()) > 0.5) * torch.randint(1, 257, (200, 20), device=device()).float())
    with torch.no_grad():
        q, k = a.split(a.q(ask)), a.split(a.k(tokens))
        ask *= 60 / (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).std()
    for Attention.fused in (False, True):
        results.append(a(ask, tokens, good).detach())
    Attention.fused = usual
    return float((results[0] - results[1]).abs().max())


if __name__ == "__main__":
    report.start("e0_check")
    good, out = True, {}
    for o in (Options(channels=16, blocks=4, heads=2), Options(channels=16, blocks=4, heads=2, kind="relu"), Options(channels=16, blocks=4, heads=2, ahead=0), Options(net="cnn", channels=16, blocks=4, heads=2)):
        a, b = streaming(o)
        fine = a < 1e-3 and b < 1e-6
        good &= fine
        print(f"1  {o.net:5s} {o.kind:7s} look-ahead {o.ahead}: strip by strip differs by {a:.1e}, unseen lines change the result by {b:.1e}   "
              + ("ok" if fine else "PROBLEM"))
    x = np.clip(2000 + np.cumsum(np.random.default_rng(0).integers(-3, 4, (40, 50, 30)), -1) * 5, 0, 4095)
    bits, coded = encode(x)
    fine = np.array_equal(decode(coded), x)
    good &= fine
    print(f"2  CCSDS 123: {bits / x.size:.2f} bits per value, lossless: {'ok' if fine else 'PROBLEM'}")
    for (name, condition), aim in EXPECTED.items():
        d = test_case(name, condition, columns=False, strict=False)
        p, s = metrics.psnr(bands(d), d["full"]["clean"]), metrics.sam(bands(d), d["full"]["clean"])
        fine = abs(p - aim) < 0.1
        good &= fine
        out[f"{name}_{condition}"] = [round(p, 3), round(s, 4)]
        print(f"3  linear stage, {name}, {condition}: {p:.2f} dB (expected {aim:.2f}), {s:.2f} degrees   {'ok' if fine else 'PROBLEM'}", flush=True)
    for o in (Options(channels=32, blocks=2, heads=2), Options(channels=48, blocks=2, heads=4)):
        d, g, note = two_ways(o)
        fine = d < 1e-3 and g < 1e-3
        good &= fine
        print(f"4  fast attention on {device()}, {o.channels} channels: result differs by {d:.1e}, gradients by {g:.1e}{note}   {'ok' if fine else 'PROBLEM'}")
    d = clear_preferences()
    good &= d < 1e-3
    print(f"4  fast attention with very clear preferences: result differs by {d:.1e}   {'ok' if d < 1e-3 else 'PROBLEM'}")
    print("\nEverything works on this computer." if good else "\nSomething is different here. Please push the log.")
    failed = not good
    report.save("e0/check.json", dict(good=bool(good), linear=out))
    raise SystemExit(1 if failed else 0)                                 # tools.run_plan stops if something is wrong
