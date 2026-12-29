"""Hi-AM census: exact arithmetic on the numbers in arXiv:2612.44425's abstract.

Only the abstract was read. Nothing here reimplements Hi-AM, its DiT/DDT
backbone, mean-flow action generation, LIBERO-Plus, SIMPLE, or the real
humanoid suites; toy models are labelled as toys.
"""
from fractions import Fraction
import math

# --- Numbers stated in the abstract (percentages kept as exact tenths) ---
HI_AM_PARAMS_B = Fraction(9, 10)     # 0.9B parameters
BIG_PARAMS_B = Fraction(6)           # Fast-WAM and OpenWAM-alpha, both 6B
DENOISE_STEPS = 2                    # 2-step action denoising
HI_AM = Fraction(681, 10)            # LIBERO-Plus perturbed, no pretraining
FAST_WAM = Fraction(538, 10)         # 6B Fast-WAM
COMPACT_BEST = Fraction(583, 10)     # compact WAMs: 58.3% and 25.3%
COMPACT_WORST = Fraction(253, 10)
OPENWAM = Fraction(677, 10)          # 6B pretrained OpenWAM-alpha
HI_AM_PRETRAINED = Fraction(822, 10)  # + embodied pretraining, same 0.9B
REAL_SUITE_A = Fraction(85)          # two real-world humanoid task suites
REAL_SUITE_B = Fraction(70)

LIBERO_SCORES = {
    "Hi-AM 0.9B (no pretraining)": HI_AM,
    "Fast-WAM 6B": FAST_WAM,
    "compact WAM (best)": COMPACT_BEST,
    "compact WAM (worst)": COMPACT_WORST,
    "OpenWAM-alpha 6B (pretrained)": OPENWAM,
    "Hi-AM 0.9B (embodied pretraining)": HI_AM_PRETRAINED,
}


def size_ratio(big=BIG_PARAMS_B, small=HI_AM_PARAMS_B):
    """How many times larger the 6B baselines are than Hi-AM."""
    return Fraction(big) / Fraction(small)


def gap_points(a, b):
    """Score gap in percentage points, a minus b."""
    return Fraction(a) - Fraction(b)


def failure_rate(score):
    """Failure percentage implied by a success score."""
    return Fraction(100) - Fraction(score)


def failure_cut(a, b):
    """Fraction of b's failures that a removes (a scores higher)."""
    return gap_points(a, b) / failure_rate(b)


def rounding_interval(score_tenths):
    """[lo, hi) interval a one-decimal percentage can round from."""
    s = Fraction(score_tenths)
    return s - Fraction(1, 20), s + Fraction(1, 20)


def gap_rounding_bounds(a, b):
    """Bounds on the true gap given both scores are rounded to 0.1."""
    a_lo, a_hi = rounding_interval(a)
    b_lo, b_hi = rounding_interval(b)
    return a_lo - b_hi, a_hi - b_lo


def points_per_billion(score, params_b):
    """Toy efficiency metric: score points per billion parameters.

    Linear in score, so it flatters small models near a score ceiling;
    it is a census ratio, not a capability measure.
    """
    return Fraction(score) / Fraction(params_b)


def weight_gb(params_b, bytes_per_param=2):
    """Toy weight footprint in GB (BF16 = 2 bytes/param by default)."""
    return Fraction(params_b) * bytes_per_param


def compute_proxy(params_b, steps):
    """Toy per-action compute proxy: params x denoising steps (B-steps)."""
    return Fraction(params_b) * steps


def breakeven_steps(big_params_b, small_params_b, small_steps):
    """Steps at which a big model matches the small model's proxy compute."""
    return compute_proxy(small_params_b, small_steps) / Fraction(big_params_b)


def pooled_bounds(a, b):
    """Pooled success over two suites lies strictly between the two rates
    (unless one suite is empty); equal weighting gives the midpoint."""
    lo, hi = min(Fraction(a), Fraction(b)), max(Fraction(a), Fraction(b))
    return lo, (lo + hi) / 2, hi


def min_denominator(percent):
    """Smallest episode count that yields this exact percentage as k/n."""
    return (Fraction(percent) / 100).denominator


def episodes_to_resolve(gap_fraction, p=0.68, z=1.96):
    """Toy: episodes per arm for an unpaired two-proportion test to resolve
    a gap (as a fraction, e.g. 0.004) at roughly 95% confidence."""
    return 2 * p * (1 - p) * (z / gap_fraction) ** 2


def wilson_interval(successes, n, z=1.96):
    """Toy Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half
