"""Observables for the QUR search, all positive and handled as logarithms (plan, Phase 7.1).

Every observable is a monomial in the frame channels and C_TOV, so its logarithm is a linear
combination of log-channels plus a multiple of ln C_TOV:

    ln y = sum_c a_c ln(channel_c) + b ln C_TOV

and the same coefficients give its Jacobian from the channel Jacobians. In geometric units
(G = c = M_sun = 1), with M~ = M/M_TOV and R~ = R_e/R_TOV:

    C      = M/R_e         = (M~/R~) C_TOV         compactness (needs C_TOV of the EOS)
    MOmega = M Omega       = chi / I_bar           (I = J/Omega, I_bar = I/M^3, chi = J/M^2)
    sigma  = Omega^2 R_e^3/M = chi^2 / (I_bar^2 C^3)   (Papigkiotis et al.'s spin parameter)

eta and Omega/Omega_K are excluded from the search: eta needs the Kepler model at the same e_c
(it is a coordinate, not a property of one star), and both are fixed to 1 at mass shedding.

Qbar (the quadrupole, frames schema 3 channel Q_bar) exists only in frames built from the
quadrupole-fixed RNS; `available(channel_names)` drops observables whose channels a frame lacks.
RNS's Q_bar carries ~1e-3 noise below u ~ 0.45 (Something_with_rns VERIFICATION.md section 4), so a
subset containing it is scored on u >= U_MIN["Qbar"] only (`u_min(subset)`).
"""
from __future__ import annotations

import itertools

CHANNELS = ("M_over_MTOV", "R_e_over_RTOV", "Rp_over_Re", "chi", "eta", "I_bar", "Omega_over_OmegaK",
            "T_W", "M0_over_M")                     # + "Q_bar" in frames schema 3

# name -> ({channel: exponent}, exponent of C_TOV)
OBSERVABLES = {
    "M": ({"M_over_MTOV": 1}, 0),
    "R": ({"R_e_over_RTOV": 1}, 0),
    "Rp_Re": ({"Rp_over_Re": 1}, 0),
    "chi": ({"chi": 1}, 0),
    "Ibar": ({"I_bar": 1}, 0),
    "TW": ({"T_W": 1}, 0),
    "M0_M": ({"M0_over_M": 1}, 0),
    "C": ({"M_over_MTOV": 1, "R_e_over_RTOV": -1}, 1),
    "MOmega": ({"chi": 1, "I_bar": -1}, 0),
    "sigma": ({"chi": 2, "I_bar": -2, "M_over_MTOV": -3, "R_e_over_RTOV": 3}, -3),
    "Qbar": ({"Q_bar": 1}, 0),
}
# C_TOV as a frame channel (scripts/add_ctov_channel.py): the same value at every node of an EOS. The normalised
# frames do not carry the mass-radius scale, so without it C = (M~/R~) C_TOV needs a head ln C_TOV(z) fitted on
# the codes (search.fit_ctov_head, good to 0.1-0.8 %). With the channel, the decoder outputs C_TOV(z) and every
# observable with C_TOV becomes a monomial of channels (`exponents` folds the C_TOV exponent into it).
CTOV_CHANNEL = "C_TOV"
# Not in the search (see above), but usable as an extra member where a test asks for it (quad_search.py):
EXTRA = {
    "OmK": ({"Omega_over_OmegaK": 1}, 0),
    "eta": ({"eta": 1}, 0),
    "CTOV": ({CTOV_CHANNEL: 1}, 0),
    "Rpc": ({"Rp_circ_over_Re": 1}, 0),      # circumferential-type axis ratio R(mu=1)/R(mu=0), frames schema 4
}
# observables that are undefined or identically 0 / 1 on the static row (u = 0)
NOT_STATIC = {"Rp_Re", "chi", "Ibar", "TW", "MOmega", "sigma", "Qbar"}
# the smallest u at which an observable is usable (RNS precision)
U_MIN = {"Qbar": 0.45}
# ... and on the Kepler row nothing is excluded except the coordinates eta and Omega/Omega_K

# subsets whose members are exactly dependent by construction (trivially "universal")
EXACT = [{"chi", "Ibar", "MOmega"}, {"MOmega", "sigma", "C"}]


def exponents(name: str, channel_names) -> tuple[list[float], float]:
    """Exponent vector over the frame's channels and the C_TOV exponent of one observable."""
    a, b = OBSERVABLES[name] if name in OBSERVABLES else EXTRA[name]
    if b and CTOV_CHANNEL in channel_names:      # the frames (and a decoder trained on them) carry C_TOV itself
        a, b = {**a, CTOV_CHANNEL: a.get(CTOV_CHANNEL, 0) + b}, 0
    return [float(a.get(c, 0)) for c in channel_names], float(b)


def candidate_subsets(names, k: int, exclude_exact: bool = True):
    out = []
    for s in itertools.combinations(names, k):
        if exclude_exact and any(e <= set(s) for e in EXACT):
            continue
        out.append(s)
    return out


def available(channel_names=None) -> list:
    """Observables computable from frames with these channels (all of them when None)."""
    if channel_names is None:
        return list(OBSERVABLES)
    have = set(channel_names)
    return [n for n, (a, _) in OBSERVABLES.items() if set(a) <= have]


def u_min(subset) -> float:
    """Smallest usable u for a subset: the largest U_MIN of its members (0 if none has one)."""
    return max([U_MIN.get(n, 0.0) for n in subset] + [0.0])


def static_names(channel_names=None):
    return [n for n in available(channel_names) if n not in NOT_STATIC]


def kepler_names(channel_names=None):
    return available(channel_names)
