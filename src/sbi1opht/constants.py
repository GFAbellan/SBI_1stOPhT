"""Physical and numerical constants shared across the package.

Centralizing these avoids magic-number repetition, e.g. so the LISA arm
length and speed of light don't get hard-coded at every call site of
`Omega_noiseh2_AA(f, L, c, P, A)`.
"""

# --- LISA instrument (arXiv:2009.11845) ---
LISA_ARM_LENGTH = 2.5e9  # [m]
SPEED_OF_LIGHT = 3.0e8  # [m/s]

# --- Mock-data generation (number of Monte-Carlo chunks per draw) ---
N_CHUNK = 94

# --- LISA observation time (3 yr science run, i.e. N_CHUNK chunks of ~11.5 days;
# sets the galactic-WD foreground's knee/cutoff, see foregrounds/analytic.py) ---
LISA_T_OBS_YR = 3.0

# --- Cosmology (Saikawa-Shirai g*/g*S reference value, used in Fhsqr/aHovera) ---
G_STAR_REF = 106.75

# --- Data layout ---
CHANNELS = ("AA", "TT")

# --- Bubble-collision envelope spectrum (Lewicki & Vaskonen, arXiv:2208.11697) ---
# NOTE: there is a longstanding open question about this value --
#     "fboverBetaenv = 0.64  # should this be 0.64 or 0.21?"
# Table 1 of the reference note lists f_b*/beta* = 0.21 for the envelope model,
# so 0.64 may be a typo/bug -- but it is preserved here for fidelity with
# previously validated results. Flag this for the user if they want it
# changed; do not "fix" it silently.
BUBBLE_ENVELOPE_N1 = 3.1
BUBBLE_ENVELOPE_N2 = -1.0
BUBBLE_ENVELOPE_A1 = 2.1
BUBBLE_ENVELOPE_FB_OVER_BETA = 0.64  # should this be 0.64 or 0.21? (kept as previously validated)
BUBBLE_ENVELOPE_DELTA = 0.03
