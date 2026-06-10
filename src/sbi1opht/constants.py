"""Physical and numerical constants shared across the package.

Centralizing these avoids the magic-number repetition of the original
Julia code, where e.g. `Omega_noiseh2_AA.(f, 2.5e9, 3e8, P, A)` hard-codes
the LISA arm length and speed of light at every call site.
"""

# --- LISA instrument (arXiv:2009.11845) ---
LISA_ARM_LENGTH = 2.5e9  # [m]
SPEED_OF_LIGHT = 3.0e8  # [m/s]

# --- Mock-data generation (matches CUDA.jl `N_chunk` in different_signals_newbin) ---
N_CHUNK = 94

# --- Cosmology (Saikawa-Shirai g*/g*S reference value, used in Fhsqr/aHovera) ---
G_STAR_REF = 106.75

# --- Data layout ---
CHANNELS = ("AA", "TT")

# --- Bubble-collision envelope spectrum (Lewicki & Vaskonen, arXiv:2208.11697) ---
# Hard-coded in Omega_bubble_coll_envelope (different_signals.jl:71-75).
# NOTE: the original code carries the comment
#     "fboverBetaenv = 0.64  #GFA: should this be 0.64 or 0.21?"
# Table 1 of the reference note lists f_b*/beta* = 0.21 for the envelope model,
# so 0.64 may be a typo/bug in the original -- but req #8 asks for identical
# physics, so we preserve 0.64 here. Flag this for the user if they want it
# changed; do not "fix" it silently.
BUBBLE_ENVELOPE_N1 = 3.1
BUBBLE_ENVELOPE_N2 = -1.0
BUBBLE_ENVELOPE_A1 = 2.1
BUBBLE_ENVELOPE_FB_OVER_BETA = 0.64  # GFA: should this be 0.64 or 0.21? (kept identical to original)
BUBBLE_ENVELOPE_DELTA = 0.03
