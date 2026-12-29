"""Print the seven census tables for hi-am-lab (exact Fractions)."""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hi_am_lab import (  # noqa: E402
    COMPACT_BEST,
    COMPACT_WORST,
    FAST_WAM,
    HI_AM,
    HI_AM_PARAMS_B,
    HI_AM_PRETRAINED,
    LIBERO_SCORES,
    OPENWAM,
    REAL_SUITE_A,
    REAL_SUITE_B,
    breakeven_steps,
    compute_proxy,
    episodes_to_resolve,
    failure_cut,
    failure_rate,
    gap_points,
    gap_rounding_bounds,
    min_denominator,
    points_per_billion,
    pooled_bounds,
    size_ratio,
    weight_gb,
    wilson_interval,
)


def pct(fr):
    return f"{float(fr):.2f}%"


print("== Table 1: LIBERO-Plus perturbed scores from the abstract ==")
for name, score in LIBERO_SCORES.items():
    print(f"{name:42s} {float(score):5.1f}%  failure {float(failure_rate(score)):5.1f}%")

print("\n== Table 2: Hi-AM margins and failure cuts ==")
for name, base in [("Fast-WAM 6B", FAST_WAM), ("compact best", COMPACT_BEST),
                   ("compact worst", COMPACT_WORST), ("OpenWAM-alpha 6B", OPENWAM)]:
    print(f"vs {name:18s} gap {float(gap_points(HI_AM, base)):5.1f} pts, "
          f"failure cut {failure_cut(HI_AM, base)} = {pct(failure_cut(HI_AM, base) * 100)}")
lo, hi = gap_rounding_bounds(HI_AM, OPENWAM)
print(f"OpenWAM gap under 0.1 rounding: [{float(lo):.1f}, {float(hi):.1f}) pts")

print("\n== Table 3: embodied pretraining lift at the same 0.9B ==")
print(f"68.1 -> 82.2: +{float(gap_points(HI_AM_PRETRAINED, HI_AM)):.1f} pts, "
      f"failure cut {failure_cut(HI_AM_PRETRAINED, HI_AM)} "
      f"= {pct(failure_cut(HI_AM_PRETRAINED, HI_AM) * 100)}")
print(f"lift / OpenWAM margin = {gap_points(HI_AM_PRETRAINED, HI_AM) / gap_points(HI_AM, OPENWAM)}"
      f" = {float(gap_points(HI_AM_PRETRAINED, HI_AM) / gap_points(HI_AM, OPENWAM)):.2f}x")
print(f"pretrained Hi-AM vs pretrained OpenWAM-alpha: "
      f"+{float(gap_points(HI_AM_PRETRAINED, OPENWAM)):.1f} pts")

print("\n== Table 4: size and toy efficiency ==")
print(f"size ratio 6B / 0.9B = {size_ratio()} = {float(size_ratio()):.3f}x")
for name, score, params in [("Hi-AM", HI_AM, HI_AM_PARAMS_B),
                            ("Hi-AM pretrained", HI_AM_PRETRAINED, HI_AM_PARAMS_B),
                            ("Fast-WAM", FAST_WAM, Fraction(6)),
                            ("OpenWAM-alpha", OPENWAM, Fraction(6))]:
    ppb = points_per_billion(score, params)
    print(f"{name:18s} {ppb} = {float(ppb):.2f} pts/B (toy, linear in score)")
print(f"weights BF16 toy: Hi-AM {float(weight_gb(HI_AM_PARAMS_B)):.1f} GB, "
      f"6B {float(weight_gb(6)):.1f} GB; INT8: {float(weight_gb(HI_AM_PARAMS_B, 1)):.1f} vs "
      f"{float(weight_gb(6, 1)):.1f} GB")

print("\n== Table 5: toy compute proxy (params x denoising steps) ==")
print(f"Hi-AM 0.9B x 2 steps = {compute_proxy(HI_AM_PARAMS_B, 2)} B-steps")
print(f"6B break-even steps = {breakeven_steps(6, HI_AM_PARAMS_B, 2)} "
      f"(one 6B step = {compute_proxy(6, 1) / compute_proxy(HI_AM_PARAMS_B, 2)}x the proxy)")
print("Baseline step counts, DDT head size (discarded at inference) and the")
print("frozen encoder size are not stated, so true onboard cost is undetermined.")

print("\n== Table 6: real-world humanoid suites (denominators unstated) ==")
lo, mid, hi = pooled_bounds(REAL_SUITE_A, REAL_SUITE_B)
print(f"85% and 70%: gap 15 pts, failure 15% vs 30% (exactly 2x), "
      f"pooled in ({float(lo):.0f}, {float(hi):.0f}), equal-weight {float(mid):.1f}%")
print(f"smallest denominators: 85% = 17/{min_denominator(REAL_SUITE_A)}, "
      f"70% = 7/{min_denominator(REAL_SUITE_B)}")
w_lo, w_hi = wilson_interval(17, 20)
print(f"toy Wilson 95% for 17/20: [{w_lo:.3f}, {w_hi:.3f}]")

print("\n== Table 7: toy episodes/arm to resolve each margin (unpaired) ==")
for name, gap in [("0.4 pts (OpenWAM)", 0.004), ("9.8 pts (compact best)", 0.098),
                  ("14.1 pts (pretraining lift)", 0.141), ("14.3 pts (Fast-WAM)", 0.143)]:
    print(f"{name:28s} ~{episodes_to_resolve(gap):,.0f} episodes/arm")
print(f"68.1% as a raw count needs denominator {min_denominator(HI_AM)} (681/1000);")
print("more likely a mean over tasks/perturbations, which the abstract omits.")
