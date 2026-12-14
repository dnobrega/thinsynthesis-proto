"""Physical constants (CGS, CODATA 2018) and length units."""

K_B_CGS = 1.380649e-16  # erg K^-1
AMU_G = 1.66053906660e-24  # g
C_KMS = 299792.458  # km s^-1

LENGTH_UNITS = {"cm": 1.0, "km": 1.0e5, "Mm": 1.0e8}


def grph_from_abundances(abund_dex, aweight):
    """Mean mass per hydrogen atom [g]: m_u * sum_i 10^(A_i - 12) * aweight_i.

    With the 'abund' / 'aweight' entries of a Bifrost tabparam.in this gives the grph that
    the EOS uses (2.2726e-24 g for the standard solar mixture), so n_H = rho / grph.
    """
    import numpy as np

    ab = np.asarray(abund_dex, dtype=float)
    aw = np.asarray(aweight, dtype=float)
    if ab.shape != aw.shape:
        raise ValueError("abund_dex and aweight must have the same length")
    return float(np.sum(10.0 ** (ab - 12.0) * aw) * AMU_G)
