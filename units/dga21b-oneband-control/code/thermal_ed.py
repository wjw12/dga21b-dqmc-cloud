#!/usr/bin/env python3
"""Grand-canonical thermal exact diagonalization of the one-band Hubbard model on a small periodic Lx x Ly torus
(at most 8 sites), with Lehmann sums for chi_m(q, i Omega_m), G(k, i nu_n), Sigma(k, i nu_n) and the double occupancy.

  thermal_ed.py --lx 2 --ly 2 --u 9.9 --beta 9.6 --out ed_2x2.h5 [--mu MU] [--nbos 4] [--nfer 8] [--wcut 1e-14]

H - mu N = sum_ij h_ij c+_i c_j + U sum_i n_up n_dn - mu N. The one-body matrix is the lattice sum folded onto the
torus, h_ij = (1/N) sum_k eps_k e^{i k (r_i - r_j)} with eps_k = -2 t (cos kx + cos ky) on the torus momenta, which is
the matrix a ladder on the Lx x Ly k-grid and a determinant QMC on the same torus use. On a 2-site-wide torus this
doubles the axial hopping.

Every (N_up, N_dn) sector is diagonalized in full (largest: 4900 states at 8 sites). The thermal sums keep every
state as an intermediate state and drop initial states with Boltzmann weight below `wcut` of the partition sum; the
dropped weight is written to the output. No code is shared with solvers/cluster-ed (ed3 is the cross-check).
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np

import obsfile


def torus(lx: int, ly: int, t: float = 1.0):
    """Sites r = (x, y), index x * ly + y; folded one-body matrix; momenta k[ix, iy]."""
    sites = np.array([(x, y) for x in range(lx) for y in range(ly)])
    eps = obsfile.eps_k(lx, ly, t)
    kx = 2 * np.pi * np.arange(lx) / lx
    ky = 2 * np.pi * np.arange(ly) / ly
    d = sites[:, None, :] - sites[None, :, :]
    ph = np.exp(1j * (kx[:, None, None, None] * d[None, None, :, :, 0] + ky[None, :, None, None] * d[None, None, :, :, 1]))
    h = np.einsum("xy,xyij->ij", eps, ph) / (lx * ly)
    assert np.abs(h.imag).max() < 1e-12
    return sites, h.real, kx, ky


class Species:
    """One spin species with n particles on ns sites: basis bit strings and the hopping matrix."""

    def __init__(self, ns: int, n: int, h: np.ndarray):
        self.ns, self.n = ns, n
        self.states = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(ns), n)), dtype=np.int64)
        self.index = {int(s): m for m, s in enumerate(self.states)}
        self.dim = len(self.states)
        self.occ = ((self.states[:, None] >> np.arange(ns)[None, :]) & 1).astype(float)  # [state, site]
        hop = np.zeros((self.dim, self.dim))
        for m, s in enumerate(self.states):
            s = int(s)
            for i in range(ns):
                if not (s >> i) & 1:
                    continue
                for j in range(ns):
                    if j == i or (s >> j) & 1 or h[j, i] == 0.0:
                        continue
                    lo, hi = min(i, j), max(i, j)
                    between = bin(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count("1")
                    hop[self.index[s ^ (1 << i) ^ (1 << j)], m] += (-1.0) ** between * h[j, i]
        self.hop = hop + np.diag(self.occ @ np.diag(h))


def annihilators(big: Species, small: Species) -> np.ndarray:
    """c[site, state_small, state_big] with the sign (-1)^(number of occupied sites below `site`)."""
    c = np.zeros((big.ns, small.dim, big.dim))
    for m, s in enumerate(big.states):
        s = int(s)
        for i in range(big.ns):
            if (s >> i) & 1:
                c[i, small.index[s ^ (1 << i)], m] = (-1.0) ** bin(s & ((1 << i) - 1)).count("1")
    return c


class ThermalED:
    def __init__(self, lx: int, ly: int, u: float, mu: float | None = None, t: float = 1.0, log=print,
                 cache: str | Path | None = None):
        """cache: folder for the eigen-decomposition (about 1.3 GB at 8 sites), reused across temperatures."""
        self.lx, self.ly, self.ns, self.u, self.t = lx, ly, lx * ly, u, t
        self.mu = 0.5 * u if mu is None else mu
        assert self.ns <= 8, "full diagonalization of every sector is written for at most 8 sites"
        self.sites, self.h, self.kx, self.ky = torus(lx, ly, t)
        self.eps = obsfile.eps_k(lx, ly, t)
        ns = self.ns
        self.sp = [Species(ns, n, self.h) for n in range(ns + 1)]
        self.ann = [None] + [annihilators(self.sp[n], self.sp[n - 1]) for n in range(1, ns + 1)]
        self.ev, self.vec = {}, {}
        t0 = time.perf_counter()
        cfile = None if cache is None else Path(cache) / f"ed_{lx}x{ly}_U{u:.6f}_mu{self.mu:.6f}_t{t:.6f}.npz"
        if cfile is not None and cfile.exists():
            with np.load(cfile) as z:
                for nu in range(ns + 1):
                    for nd in range(ns + 1):
                        self.ev[nu, nd], self.vec[nu, nd] = z[f"e_{nu}_{nd}"], z[f"v_{nu}_{nd}"]
            log(f"read the eigen-decomposition from {cfile}")
        for nu in range(ns + 1) if not self.ev else ():
            for nd in range(ns + 1):
                su, sd = self.sp[nu], self.sp[nd]
                # basis index = iu * Dd + id ; all up operators stand left of all down operators
                hmat = np.kron(su.hop, np.eye(sd.dim)) + np.kron(np.eye(su.dim), sd.hop)
                docc = (su.occ @ sd.occ.T).ravel()
                hmat[np.diag_indices_from(hmat)] += u * docc - self.mu * (nu + nd)
                self.ev[nu, nd], self.vec[nu, nd] = np.linalg.eigh(hmat)
        log(f"diagonalized {len(self.ev)} sectors of the {lx} x {ly} torus in {time.perf_counter() - t0:.1f} s")
        if cfile is not None and not cfile.exists():
            cfile.parent.mkdir(parents=True, exist_ok=True)
            tmp = cfile.with_suffix(".tmp.npz")
            np.savez(tmp, **{f"e_{a}_{b}": v for (a, b), v in self.ev.items()}, **{f"v_{a}_{b}": v for (a, b), v in self.vec.items()})
            tmp.replace(cfile)
        self.e0 = min(e[0] for e in self.ev.values())

    # ---------------------------------------------------------------------------------------------- thermal weights
    def weights(self, beta: float, wcut: float):
        """Per sector: Boltzmann weights w (normalized by Z) and the indices of the kept (populated) states."""
        z = sum(np.exp(-beta * (e - self.e0)).sum() for e in self.ev.values())
        w = {s: np.exp(-beta * (e - self.e0)) / z for s, e in self.ev.items()}
        pop = {s: np.nonzero(x > wcut)[0] for s, x in w.items()}
        dropped = float(sum(x[x <= wcut].sum() for x in w.values()))
        return w, pop, dropped

    def diag_op(self, sector, per_site: np.ndarray, which: str) -> np.ndarray:
        """Diagonal of sum_i per_site[i] * O_i, O = n_up ('u'), n_dn ('d'), n_up n_dn ('ud'), in the product basis."""
        su, sd = self.sp[sector[0]], self.sp[sector[1]]
        if which == "u":
            return np.repeat(su.occ @ per_site, sd.dim)
        if which == "d":
            return np.tile(sd.occ @ per_site, su.dim)
        return ((su.occ * per_site[None, :]) @ sd.occ.T).ravel()

    def static(self, beta: float, wcut: float = 1e-14) -> dict:
        w, pop, dropped = self.weights(beta, wcut)
        ones = np.ones(self.ns)
        n = docc = energy = 0.0
        for s, e in self.ev.items():
            p = pop[s]
            if len(p) == 0:
                continue
            v = self.vec[s][:, p]
            n += float(w[s][p] @ np.einsum("ia,i,ia->a", v, self.diag_op(s, ones, "u") + self.diag_op(s, ones, "d"), v))
            docc += float(w[s][p] @ np.einsum("ia,i,ia->a", v, self.diag_op(s, ones, "ud"), v))
            energy += float(w[s][p] @ (e[p] + self.mu * sum(s)))
        return {"density": n / self.ns, "docc": docc / self.ns, "energy_per_site": energy / self.ns, "dropped_weight": dropped}

    # ------------------------------------------------------------------------------------------------ spin response
    def _sz_elements(self, beta, wcut):
        """Yields (w_a, E_a, E_b, |<a|S_z(q)|b>|^2[q; a_pop, b], |<b|S_z(q)|a>|^2[q; b, a_pop]) per sector."""
        w, pop, _ = self.weights(beta, wcut)
        qph = np.exp(-1j * (self.kx[:, None, None] * self.sites[None, None, :, 0]
                            + self.ky[None, :, None] * self.sites[None, None, :, 1]))  # [ix, iy, site]
        for s, e in self.ev.items():
            p = pop[s]
            if len(p) == 0:
                continue
            v, vp = self.vec[s], self.vec[s][:, p]
            su, sd = self.sp[s[0]], self.sp[s[1]]
            # S_z(q) = (1/2) sum_r e^{-i q r} (n_up - n_dn): diagonal in the product basis
            diag = 0.5 * (np.repeat(su.occ @ qph.reshape(-1, self.ns).T, sd.dim, axis=0)
                          - np.tile(sd.occ @ qph.reshape(-1, self.ns).T, (su.dim, 1)))  # [state, q]
            for iq in range(diag.shape[1]):
                col = v.T @ (diag[:, iq, None] * vp)           # <b|S_q|a_pop>   [b, a]
                row = (v.T @ (np.conj(diag[:, iq, None]) * vp)).conj().T  # <a_pop|S_q|b>   [a, b]
                yield s, iq, w[s], p, e, np.abs(row) ** 2, np.abs(col) ** 2

    def chi_spin(self, beta: float, nbos: int = 4, wcut: float = 1e-14, taus: np.ndarray | None = None) -> dict:
        """chi_zz(q, i Omega_m) = int_0^beta dtau e^{i Omega_m tau} (1/N) <S_z(q, tau) S_z(-q, 0)>, m = 0..nbos-1, and
        (if `taus` is given) the correlation function itself at those tau. Also S(q) = C(q, tau = 0)."""
        om = 2 * np.pi * np.arange(nbos) / beta
        chi = np.zeros((self.lx * self.ly, nbos))
        sq = np.zeros(self.lx * self.ly)
        ctau = None if taus is None else np.zeros((self.lx * self.ly, len(taus)))
        for s, iq, w, p, e, m_ab, m_ba in self._sz_elements(beta, wcut):
            wa = w[p]
            is_pop = np.zeros(len(e), bool)
            is_pop[p] = True
            d = e[None, :] - e[p][:, None]  # E_b - E_a  [a, b]
            sq[iq] += float(wa @ m_ab.sum(axis=1))
            if ctau is not None:
                for it, tau in enumerate(taus):
                    ctau[iq, it] += float(np.sum(wa[:, None] * m_ab * np.exp(-tau * d), where=(tau * d < 700)))
            # both states kept: |M_ab|^2 (w_a - w_b) / (d - i Omega), the limit beta w_a at d = 0 (m = 0 only)
            dpp, mpp = d[:, p], m_ab[:, p]
            x = beta * dpp
            small = np.abs(x) < 1e-6
            f0 = np.where(small, beta * (1.0 - 0.5 * x), -np.expm1(-x) / np.where(small, 1.0, dpp))
            chi[iq, 0] += float(np.sum(wa[:, None] * mpp * f0))
            for m in range(1, nbos):
                # (w_a - w_b) d / (d^2 + Omega^2): real part; the imaginary parts cancel between (a, b) and (b, a)
                chi[iq, m] += float(np.sum(mpp * (wa[:, None] - wa[None, :]) * dpp / (dpp**2 + om[m] ** 2)))
            # initial state kept, intermediate state dropped (w_b < wcut): w_a |M_ab|^2 / (d - i Om) + w_a |M_ba|^2 / (d + i Om)
            un = ~is_pop
            if un.any():
                du = d[:, un]
                for m in range(nbos):
                    chi[iq, m] += float(np.sum(wa[:, None] * (m_ab[:, un] + m_ba.T[:, un]) * du / (du**2 + om[m] ** 2)))
        shape = (self.lx, self.ly)
        out = {"chi_zz": chi.reshape(shape + (nbos,)) / self.ns, "s_zz": sq.reshape(shape) / self.ns}
        if ctau is not None:
            out["c_zz_tau"] = ctau.reshape(shape + (len(taus),)) / self.ns
        return out

    def s_zz_direct(self, beta: float, wcut: float = 1e-14) -> np.ndarray:
        """S(q) = (1/N) <S_z(q) S_z(-q)> as the thermal expectation of the diagonal operator |S_z(q)|^2: no sum over
        intermediate states (a completeness test of chi_spin's S(q) = C(q, tau = 0))."""
        w, pop, _ = self.weights(beta, wcut)
        qph = np.exp(-1j * (self.kx[:, None, None] * self.sites[None, None, :, 0]
                            + self.ky[None, :, None] * self.sites[None, None, :, 1])).reshape(-1, self.ns)
        sq = np.zeros(self.ns)
        for s, e in self.ev.items():
            p = pop[s]
            if len(p) == 0:
                continue
            su, sd = self.sp[s[0]], self.sp[s[1]]
            diag = 0.5 * (np.repeat(su.occ @ qph.T, sd.dim, axis=0) - np.tile(sd.occ @ qph.T, (su.dim, 1)))  # [state, q]
            sq += np.einsum("ia,iq,a->q", self.vec[s][:, p] ** 2, np.abs(diag) ** 2, w[s][p])
        return sq.reshape(self.lx, self.ly) / self.ns

    def chi_spin_xx(self, beta: float, nbos: int = 4, wcut: float = 1e-14) -> np.ndarray:
        """chi_xx(q, i Omega_m) = int_0^beta dtau e^{i Omega_m tau} (1/N) <S_x(q, tau) S_x(-q, 0)> from the matrix
        elements of S^+(q) = sum_r e^{-i q r} c+_{r up} c_{r dn} between the sectors (N_up, N_dn) and (N_up + 1,
        N_dn - 1): chi_xx = [T(q) + T(-q)] / (4 N), T(q) = sum_ab (w_a - w_b) d / (d^2 + Omega^2) |<b|S^+(q)|a>|^2,
        d = E_b - E_a (beta w_a at d = 0, m = 0). Equal to chi_zz by spin rotation symmetry; shares only the
        eigen-decomposition with chi_spin. Pairs with neither state populated are dropped."""
        import scipy.sparse as sps

        w, pop, _ = self.weights(beta, wcut)
        om = 2 * np.pi * np.arange(nbos) / beta
        qph = np.exp(-1j * (self.kx[:, None, None] * self.sites[None, None, :, 0]
                            + self.ky[None, :, None] * self.sites[None, None, :, 1])).reshape(-1, self.ns)
        tq = np.zeros((self.ns, nbos))

        def add(iq, m2, wa, wb, d):  # m2 = |<b|S+|a>|^2 [b, a]; wa [a], wb [b]; d[b, a] = E_b - E_a
            x = beta * d
            small = np.abs(x) < 1e-6
            safe = np.where(small, 1.0, d)
            tq[iq, 0] += float(np.sum(m2 * np.where(small, beta * wa[None, :], (wa[None, :] - wb[:, None]) / safe)))
            for m in range(1, nbos):
                tq[iq, m] += float(np.sum(m2 * (wa[None, :] - wb[:, None]) * d / (d**2 + om[m] ** 2)))

        for (nu_, nd_), e_a in self.ev.items():
            if nu_ == self.ns or nd_ == 0:
                continue
            sa, sb = (nu_, nd_), (nu_ + 1, nd_ - 1)
            pa, pb = pop[sa], pop[sb]
            if len(pa) == 0 and len(pb) == 0:
                continue
            e_b = self.ev[sb]
            cu = [sps.csr_matrix(self.ann[nu_ + 1][r].T) for r in range(self.ns)]  # c+_up: N_up -> N_up + 1
            cd = [sps.csr_matrix(self.ann[nd_][r]) for r in range(self.ns)]        # c_dn:  N_dn -> N_dn - 1
            sp_r = [sps.kron(cu[r], cd[r], format="csr") for r in range(self.ns)]
            ua = np.ones(len(e_a), bool)
            ua[pa] = False
            for iq in range(self.ns):
                op = sum(qph[iq, r] * sp_r[r] for r in range(self.ns))
                if len(pa):  # a populated, every b
                    m2 = np.abs(self.vec[sb].T @ (op @ self.vec[sa][:, pa])) ** 2
                    add(iq, m2, w[sa][pa], w[sb], e_b[:, None] - e_a[pa][None, :])
                if len(pb) and ua.any():  # b populated, a not
                    m2 = np.abs((op.conj().T @ self.vec[sb][:, pb]).conj().T @ self.vec[sa][:, ua]) ** 2
                    add(iq, m2, w[sa][ua], w[sb][pb], e_b[pb][:, None] - e_a[ua][None, :])
        t = tq.reshape(self.lx, self.ly, nbos)
        t_minus = t[(-np.arange(self.lx)) % self.lx][:, (-np.arange(self.ly)) % self.ly]
        return (t + t_minus) / (4.0 * self.ns)

    # ------------------------------------------------------------------------------------------ one-particle Green
    def green(self, beta: float, nfer: int = 8, wcut: float = 1e-14, taus: np.ndarray | None = None) -> dict:
        """G_up(k, i nu_n) = (1/Z) sum_{a in N-1, b in N} |<a|c_k|b>|^2 (w_a + w_b) / (i nu - (E_b - E_a)); also the
        spectral norm (exactly 1) and first moment (eps_k - mu + U <n_dn>), and G(k, tau) = -<c_k(tau) c+_k(0)> if asked."""
        w, pop, _ = self.weights(beta, wcut)
        nu = (2 * np.arange(nfer) + 1) * np.pi / beta
        nk = self.ns
        kph = np.exp(-1j * (self.kx[:, None, None] * self.sites[None, None, :, 0]
                            + self.ky[None, :, None] * self.sites[None, None, :, 1])).reshape(nk, self.ns) / np.sqrt(self.ns)
        g = np.zeros((nk, nfer), complex)
        m0, m1 = np.zeros(nk), np.zeros(nk)
        gtau = None if taus is None else np.zeros((nk, len(taus)))

        def add(ik, weights, poles, el):  # el[other, kept], poles[other, kept] = E_b - E_a
            wm = weights[None, :] * el
            for n in range(nfer):
                g[ik, n] += (wm / (1j * nu[n] - poles)).sum()
            m0[ik] += wm.sum()
            m1[ik] += (wm * poles).sum()

        for (nu_, nd_), e_b in self.ev.items():
            if nu_ == 0:
                continue
            sb, sa = (nu_, nd_), (nu_ - 1, nd_)
            e_a = self.ev[sa]
            dd = self.sp[nd_].dim
            pb, pa = pop[sb], pop[sa]
            if len(pb) == 0 and len(pa) == 0:
                continue
            ck = np.tensordot(kph, self.ann[nu_], axes=(1, 0))  # c_k on the up species  [k, small, big]
            unkept_a = np.ones(len(e_a), bool)
            unkept_a[pa] = False
            for ik in range(nk):
                if len(pb):  # kept state b in the N sector: <a|c_k|b_kept>
                    vb = self.vec[sb][:, pb].reshape(self.sp[nu_].dim, dd * len(pb))
                    el = np.abs(self.vec[sa].T @ (ck[ik] @ vb).reshape(-1, len(pb))) ** 2  # [a, b_kept]
                    poles = e_b[pb][None, :] - e_a[:, None]
                    add(ik, w[sb][pb], poles, el)
                    if gtau is not None:
                        # G(tau) = -(1/Z) sum_ab e^{-beta E_a} e^{-tau (E_b - E_a)} |<a|c|b>|^2, 0 <= tau <= beta; for a
                        # not kept and b kept, e^{-beta E_a} e^{-tau (E_b - E_a)} = w_b e^{(beta - tau)(E_b - E_a)}
                        for it, tau in enumerate(taus):
                            arg = np.minimum((beta - tau) * poles[unkept_a], 700.0)
                            gtau[ik, it] -= np.sum(w[sb][pb][None, :] * el[unkept_a] * np.exp(arg))
                if len(pa):  # kept state a in the N-1 sector: <b|c+_k|a_kept>
                    va = self.vec[sa][:, pa].reshape(self.sp[nu_ - 1].dim, dd * len(pa))
                    el = np.abs(self.vec[sb].T @ (ck[ik].conj().T @ va).reshape(-1, len(pa))) ** 2  # [b, a_kept]
                    poles = e_b[:, None] - e_a[pa][None, :]
                    add(ik, w[sa][pa], poles, el)
                    if gtau is not None:
                        for it, tau in enumerate(taus):
                            arg = np.maximum(-tau * poles, -700.0)
                            gtau[ik, it] -= np.sum(w[sa][pa][None, :] * el * np.exp(arg))
        shape = (self.lx, self.ly)
        out = {"g": g.reshape(shape + (nfer,)), "norm": m0.reshape(shape), "moment1": m1.reshape(shape)}
        if gtau is not None:
            out["g_tau"] = gtau.reshape(shape + (len(taus),))
        return out


def run(lx: int, ly: int, u: float, beta: float, mu: float | None = None, nbos: int = 4, nfer: int = 8,
        wcut: float = 1e-14, log=print, cache=None) -> tuple[dict, dict]:
    ed = ThermalED(lx, ly, u, mu, log=log, cache=cache)
    st = ed.static(beta, wcut)
    chi = ed.chi_spin(beta, nbos, wcut)
    gr = ed.green(beta, nfer, wcut, taus=np.array([0.5 * beta]))
    nu = (2 * np.arange(nfer) + 1) * np.pi / beta
    sigma = 1j * nu[None, None, :] + ed.mu - ed.eps[:, :, None] - 1.0 / gr["g"]
    n_dn = 0.5 * st["density"]
    sum_rules = {
        "spectral_norm_max_dev": float(np.abs(gr["norm"] - 1.0).max()),
        "first_moment_max_dev": float(np.abs(gr["moment1"] - (ed.eps - ed.mu + u * n_dn)).max()),
        # (1/N) sum_q S_zz(q) = <S_z^2> per site = (n - 2 D) / 4
        "local_moment_dev": float(chi["s_zz"].mean() - 0.25 * (st["density"] - 2.0 * st["docc"])),
    }
    data = {"chi_m": 2.0 * chi["chi_zz"], "chi_m_err": np.zeros_like(chi["chi_zz"]),
            "sigma": sigma, "sigma_err_re": np.zeros(sigma.shape), "sigma_err_im": np.zeros(sigma.shape),
            "g": gr["g"], "docc": st["docc"], "docc_err": 0.0, "density": st["density"], "density_err": 0.0,
            "s_zz": chi["s_zz"], "g_half": -gr["g_tau"][:, :, 0], "g_half_err": np.zeros((lx, ly))}
    data.update(obsfile.derived(data["chi_m"], beta))
    data["r_err"] = np.zeros_like(data["r"])
    data["e_pole_err"] = np.zeros_like(data["e_pole"])
    info = {"code": "thermal_ed.py", "wcut": wcut, "dropped_weight": st["dropped_weight"],
            "energy_per_site": st["energy_per_site"], "ground_energy_K": ed.e0, "sum_rules": sum_rules,
            "mu": ed.mu}
    return data, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lx", type=int, required=True)
    ap.add_argument("--ly", type=int, required=True)
    ap.add_argument("--u", type=float, required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--nbos", type=int, default=4)
    ap.add_argument("--nfer", type=int, default=8)
    ap.add_argument("--wcut", type=float, default=1e-14)
    ap.add_argument("--cache", default=None, help="folder for the eigen-decomposition, reused across temperatures")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, info = run(a.lx, a.ly, a.u, a.beta, a.mu, a.nbos, a.nfer, a.wcut, cache=a.cache)
    obsfile.write_obs(a.out, method="ed", lx=a.lx, ly=a.ly, u=a.u, beta=a.beta, data=data, info=info, mu=info["mu"])
    print(f"docc {data['docc']:.10f}  n {data['density']:.10f}  sum rules {info['sum_rules']}")
    for ix, iy in obsfile.zone_boundary_path(a.lx, a.ly):
        print(f"q index ({ix}, {iy}): chi_m {data['chi_m'][ix, iy]}  r {data['r'][:, ix, iy]}")
