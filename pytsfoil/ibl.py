'''
Integral Boundary Layer (IBL) method for 2D airfoil flows.

Given edge velocity distributions derived from wall Mach numbers via isentropic
relations, integrates the boundary layer equations using:

  - Thwaites' method           (laminar region)
  - Michel's criterion         (laminar-turbulent transition)
  - Head's entrainment method  (turbulent region)

Coupling with pyTSFoil:
  - Input:  wall Mach mau/mal on grid xx, plus EMACH and REYNLD
  - Output: displacement thickness delta_star for effective-body (wall-slope)
            correction in pyTSFoil's wall BC; cf for friction drag estimation

References:
  Thwaites, B. "Approximate Calculation of the Laminar Boundary Layer."
      ARC R&M 1314, 1949.
  Head, M. R. "Entrainment in the Turbulent Boundary Layer."
      ARC R&M 3152, 1958.
  Michel, R. "Étude de la Transition sur les Profils d'Aile."
      ONERA Rep. 1/1578A, 1951.
  Ludwieg, H. & Tillmann, W. "Investigations of the Wall-Shearing Stress in
      Turbulent Boundary Layers." NACA TM 1285, 1950.
  White, F. M. Viscous Fluid Flow, 3rd ed. McGraw-Hill, 2006.
'''

import warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from typing import Dict, Optional, Tuple, Any


class IBL(object):
    '''
    Integral Boundary Layer for 2D airfoil flows.

    Usage with pyTSFoil::

        ibl = IBL(Re=pytsfoil.config['REYNLD'], M_inf=pytsfoil.config['EMACH'])
        upper = ibl.run(
            xx  = pytsfoil.mesh['xx'],
            mach = pytsfoil.data_summary['mau'],
        )
        lower = ibl.run(
            xx  = pytsfoil.mesh['xx'],
            mach = pytsfoil.data_summary['mal'],
        )
        delta_star_upper = upper['delta_star']   # wall-slope correction input
        cd_friction = ibl.friction_drag(upper, lower)   # friction drag coefficient
    '''

    def __init__(self, Re: float, M_inf: float, gamma: float = 1.4,
                 H_turbulent_max: Optional[float] = 2.6):
        '''
        Parameters
        ----------
        Re : float
            Chord-based Reynolds number (REYNLD from pyTSFoil).
        M_inf : float
            Freestream Mach number (EMACH from pyTSFoil).
        gamma : float
            Specific heat ratio, default 1.4.
        H_turbulent_max : float or None
            Upper bound on the turbulent shape factor H in Head's method
            (None = no bound). Ludwieg-Tillmann holds for H up to about 2.4,
            and without a bound the aft lower surface of loaded sections flips
            between attached (H ~ 3.5) and separated (H ~ 100) flow on
            successive coupling cycles (the Goldstein singularity of direct
            coupling). Bounding H keeps δ* continuous; separated-flow lift and
            drag are then only qualitative.
        '''
        self.Re    = Re
        self.M_inf = M_inf
        self.gamma = gamma
        self.nu    = 1.0 / Re  # chord-normalised kinematic viscosity: nu / (u_inf * c)
        # Lower bound on H1 equivalent to the bound on H (H1 decreases with H)
        self.H1_min = 3.01 if H_turbulent_max is None else self._H_to_H1(H_turbulent_max)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self,
            xx:           np.ndarray,
            mach:         np.ndarray,
            yy:           Optional[np.ndarray] = None,
            x_tr_forced:  Optional[float] = None,
            ) -> Dict[str, Any]:
        '''
        Run IBL on a single surface from leading edge (x=0) to trailing edge (x=1).

        Parameters
        ----------
        xx          : (n,)  x/c coordinates 0 → 1, from pyTSFoil mesh['xx']
        mach        : (n,)  edge Mach number at each station (mau or mal)
        yy          : (n,)  surface y/c coordinates; improves arc-length accuracy
                            for thick airfoils. If None, arc length ≈ x (flat plate).
        x_tr_forced : float or None
                            Forced transition x/c location. If given, Michel's
                            criterion is skipped and transition is fixed at this
                            chordwise position.

        Returns
        -------
        result: Dict[str, Any]
            - 's'            (n,)  arc-length / c from leading edge
            - 'ue'           (n,)  edge velocity ratio u_e / u_inf
            - 'theta'        (n,)  momentum thickness / c
            - 'delta_star'   (n,)  displacement thickness / c
            - 'H'            (n,)  shape factor H = delta_star / theta
            - 'cf'           (n,)  local skin friction coefficient
            - 'x_tr'         float transition x/c location (1.0 if fully laminar)
            - 'i_tr'         int   grid index of transition station
            - 'laminar_mask' (n,)  bool array, True where flow is laminar
        '''
        s  = self._arc_length(xx, yy)
        ue = np.maximum(self._mach_to_ue(mach), 1e-8)

        theta, H, cf, delta_star, _ = self._thwaites(s, ue)
        if x_tr_forced is not None:
            i_tr = int(np.clip(np.searchsorted(xx, x_tr_forced), 1, len(xx) - 1))
        else:
            i_tr = self._michel_transition(s, ue, theta)
        theta, H, cf, delta_star    = self._head(s, ue, mach, theta, H, i_tr)

        lam_mask          = np.zeros(len(s), dtype=bool)
        lam_mask[:i_tr]   = True

        return {
            's':            s,
            'ue':           ue,
            'theta':        theta,
            'delta_star':   delta_star,
            'H':            H,
            'cf':           cf,
            'x_tr':         float(xx[i_tr]) if i_tr < len(xx) else 1.0,
            'i_tr':         i_tr,
            'laminar_mask': lam_mask,
        }

    def run_inverse(self,
                    s:          np.ndarray,
                    ue:         np.ndarray,
                    delta_star: np.ndarray,
                    theta:      np.ndarray,
                    H:          np.ndarray,
                    i_start:    int,
                    ) -> Dict[str, np.ndarray]:
        '''
        Turbulent boundary layer in inverse form from station ``i_start`` on:
        δ*(s) is prescribed and the edge velocity is part of the solution, so the
        march continues through separation, where the direct form is singular
        (Carter, NASA TM-78690; Howlett, NASA TP-3197, "Viscous Equations for
        Separated Flow").  The equations are those of the direct march: the
        compressible momentum integral, Head's entrainment equation and the
        compressible H(H̄) of Green et al. (R&M 3791 Eq. 52), with
        H(H̄, Me)·θ = δ* closing the system; each step is implicit (backward
        Euler) and solved by Newton's method.

        Parameters
        ----------
        s, ue      : (n,) arc length and edge velocity of the direct solution (ue up to
                     ``i_start`` is kept; downstream it is the initial guess)
        delta_star : (n,) prescribed displacement thickness
        theta, H   : (n,) direct solution, giving the state at ``i_start``
        i_start    : first station of the inverse march

        Returns
        -------
        dict with 'ue', 'theta', 'H', 'cf', 'delta_star' (n,) arrays
        '''
        g2 = 0.2
        m0 = self.M_inf
        nu = self.nu
        def mach(u):   # isentropic edge Mach number from u_e / u_inf
            return np.sqrt(u**2 * m0**2 / max(1.0 + g2 * m0**2 * (1.0 - u**2), 1e-6))
        ue_v = np.asarray(ue, float).copy()
        th   = np.asarray(theta, float).copy()
        Hc   = np.asarray(H, float).copy()
        cf   = np.zeros_like(th)
        i0 = int(i_start)
        Me0 = float(mach(ue_v[i0]))
        Hk_prev = max((Hc[i0] + 1.0) / (1.0 + g2 * Me0**2) - 1.0, 1.05)
        x_prev = np.array([th[i0], self._H_to_H1(Hk_prev) * th[i0], ue_v[i0]])
        for i in range(i0 + 1, len(s)):
            ds = s[i] - s[i - 1]
            ds_target = delta_star[i]
            def residual(z):
                t, h1t, u = z
                t = max(t, 1e-10); u = max(u, 1e-4)
                H1 = max(h1t / t, 3.01)
                Hk = self._H1_to_H(H1)
                Me = float(mach(u))
                Hcomp = float(self._compressible_H(Hk, Me))
                c_f = self._compressible_cf(Hk, u * t / nu, Me)
                dudx = (u - x_prev[2]) / ds
                r1 = (t - x_prev[0]) / ds - (0.5 * c_f - (Hcomp + 2.0 - Me**2) * t / u * dudx)
                r2 = (h1t - x_prev[1]) / ds - (0.0306 * (H1 - 3.0)**(-0.6169) - h1t / u * dudx)
                r3 = (Hcomp * t - ds_target) / max(ds_target, 1e-8)
                return [r1, r2, r3]
            from scipy.optimize import fsolve
            z, info, ok, _ = fsolve(residual, x_prev, full_output=True)
            if ok != 1 or not np.all(np.isfinite(z)) or z[0] <= 0 or z[2] <= 0:
                z = x_prev.copy()   # keep the upstream state if the step fails
            x_prev = np.asarray(z, float)
            t, h1t, u = x_prev
            Hk = self._H1_to_H(max(h1t / t, 3.01))
            Me = float(mach(u))
            th[i], ue_v[i] = t, u
            Hc[i] = float(self._compressible_H(Hk, Me))
            cf[i] = self._compressible_cf(Hk, u * t / nu, Me)
        return {'ue': ue_v, 'theta': th, 'H': Hc, 'cf': cf, 'delta_star': Hc * th}

    def wall_slope_correction(self,
                              xx:         np.ndarray,
                              delta_star: np.ndarray,
                              s:          np.ndarray,
                              upper:      bool = True,
                              ue:         Optional[np.ndarray] = None,
                              mach:       Optional[np.ndarray] = None,
                              ) -> np.ndarray:
        '''
        Wall-slope correction d(δ*)/dx for viscous-inviscid interaction.

        The displacement thickness modifies the effective airfoil geometry::

            y_eff_upper(x) = y_airfoil(x) + δ*_upper(x)
            y_eff_lower(x) = y_airfoil(x) - δ*_lower(x)

        In pyTSFoil's thin-airfoil wall BC  (phi_y = dY/dx * phi_x), add
        this correction to dY/dx to account for the viscous displacement.

        When the edge velocity and Mach number are given, the transpiration
        (equivalent-source) form is used instead (Van Dalsem et al. 1987,
        eq. 9; Lock & Williams 1987, PAS 24)::

            v_w / U_inf = (1/ρ_e) d(ρ_e u_e δ*)/ds,   ρ_e, u_e scaled by ρ_inf, U_inf

        which reduces to dδ*/ds where ρ_e u_e = ρ_inf U_inf.

        Parameters
        ----------
        xx         : (n,) x/c grid
        delta_star : (n,) displacement thickness from run()
        s          : (n,) arc-length from run()
        upper      : True for upper surface (+), False for lower (-)
        ue         : (n,) edge velocity u_e/U_inf from run(), or None
        mach       : (n,) edge Mach number given to run(), or None

        Returns
        -------
        (n,) array  ±d(δ*)/dx, or the transpiration form
        '''
        if ue is not None and mach is not None:
            g   = 0.5 * (self.gamma - 1.0)
            rho = ((1.0 + g*self.M_inf**2) / (1.0 + g*np.asarray(mach)**2))**(1.0/(self.gamma - 1.0))
            d_dstar_ds = np.gradient(rho * np.asarray(ue) * delta_star, s) / rho
        else:
            d_dstar_ds = np.gradient(delta_star, s)
        dx_ds      = np.gradient(xx, s)
        sign       = +1.0 if upper else -1.0
        return sign * d_dstar_ds * dx_ds

    def friction_drag(self,
                      upper: Dict[str, Any],
                      lower: Dict[str, Any],
                      ) -> float:
        '''
        Skin friction drag coefficient: Cd_f = integral cf ds  (both surfaces).

        Parameters
        ----------
        upper, lower : result dicts from run()

        Returns
        -------
        float  Cd_f (non-dimensionalised by chord and dynamic pressure)
        '''
        return (np.trapezoid(upper['cf'], upper['s'])
                + np.trapezoid(lower['cf'], lower['s']))

    @staticmethod
    def smooth_mach(mach: np.ndarray, sigma: float) -> np.ndarray:
        '''
        Gaussian-smooth a wall Mach distribution, replacing M=0 with a small
        floor first so that stagnation points do not pollute the smoothed field.

        Parameters
        ----------
        mach  : (n,) raw wall Mach array
        sigma : Gaussian smoothing width in grid points

        Returns
        -------
        (n,) smoothed Mach array
        '''
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(np.maximum(mach, 0.05), sigma=sigma)

    @staticmethod
    def trailing_edge_velocity(xx: np.ndarray,
                               mach_upper: np.ndarray,
                               mach_lower: np.ndarray,
                               x_extrapolate: float = 0.99,
                               x_smooth: Tuple[float, float] = (0.8, 0.9),
                               n_smooth: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Edge Mach numbers near the trailing edge for the boundary layer, following
        Collyer (ARC R&M 3828, Sec. 4.3): the inviscid velocity at and next to the
        trailing edge is unreliable, so on each surface it is extrapolated linearly
        in x from the two points ahead of ``x_extrapolate`` (the last point at which
        VGK uses the inviscid velocity, about 99% chord), the two trailing-edge values
        are averaged into a single trailing-edge velocity, and the last 10% of the
        chord is smoothed by ``n_smooth`` passes of Eq. (78)
        q̂_i = (q_{i-1} + 2 q_i + q_{i+1}) / 4 with the trailing-edge value fixed,
        blended linearly into the unsmoothed values between ``x_smooth`` (80% to 90%).

        Parameters
        ----------
        xx         : (n,) x/c grid from LE to TE (shared by both surfaces)
        mach_upper : (n,) upper-surface edge Mach number
        mach_lower : (n,) lower-surface edge Mach number

        Returns
        -------
        mach_upper, mach_lower : (n,) arrays with the trailing-edge treatment
        '''
        i0 = int(np.searchsorted(xx, x_extrapolate)) - 1    # last point used from the inviscid solution
        out = []
        for mach in (mach_upper, mach_lower):
            m = np.asarray(mach, float).copy()
            slope = (m[i0] - m[i0 - 1]) / (xx[i0] - xx[i0 - 1])
            m[i0 + 1:] = m[i0] + slope * (xx[i0 + 1:] - xx[i0])
            out.append(m)
        m_te = 0.5 * (out[0][-1] + out[1][-1])
        result = []
        for m in out:
            # Single trailing-edge value, reached linearly from the last point used
            m[i0 + 1:] = m[i0] + (m_te - m[i0]) * (xx[i0 + 1:] - xx[i0]) / (xx[-1] - xx[i0])
            s = m.copy()
            j = np.nonzero(xx >= x_smooth[0])[0]
            for _ in range(n_smooth):
                s[j[:-1]] = 0.25 * (s[j[:-1] - 1] + 2.0 * s[j[:-1]] + s[j[:-1] + 1])
            w = np.clip((xx - x_smooth[0]) / (x_smooth[1] - x_smooth[0]), 0.0, 1.0)
            result.append((1.0 - w) * m + w * s)
        return result[0], result[1]

    @staticmethod
    def clip_and_smooth_slope(arr: np.ndarray,
                              sigma: float,
                              max_val: float) -> np.ndarray:
        '''
        Clip a wall-slope correction to ±max_val, then Gaussian-smooth it.

        Parameters
        ----------
        arr     : (n,) slope correction array d(δ*)/dx
        sigma   : Gaussian smoothing width in grid points
        max_val : symmetric clip bound

        Returns
        -------
        (n,) clipped and smoothed array
        '''
        from scipy.ndimage import gaussian_filter1d
        arr = np.clip(arr, -max_val, max_val)
        return gaussian_filter1d(arr, sigma=sigma)

    @staticmethod
    def repair_dstar(xx: np.ndarray,
                     dstar: np.ndarray,
                     outlier_sigma: float = 5.0,
                     x_search: float = 0.9,
                     x_reference: float = 0.7) -> Tuple[np.ndarray, int]:
        '''
        Detect trailing-edge blow-up in a δ* (or θ) distribution and replace
        the outlier tail with linear extrapolation from the last stable points.

        The Head ODE can diverge near the trailing edge when the edge-velocity
        gradient is large.  This method identifies the first point aft of
        ``x_search`` where |dδ*/dx| exceeds ``outlier_sigma`` times the
        median |dδ*/dx| ahead of ``x_reference``, then linearly
        extrapolates from the two preceding points to the trailing edge.

        The search starts at x/c = 0.9 rather than mid-chord: a shock near
        mid-chord raises δ* steeply, and taking that rise for a trailing-edge
        blow-up extrapolates δ* to several times its value, which lowers the
        lift, moves the shock and turns the repair off again (a limit cycle
        on the CRM sections).

        Parameters
        ----------
        xx            : (n,) x/c grid
        dstar         : (n,) δ* or θ distribution from run()
        outlier_sigma : detection threshold (multiple of upstream median gradient)
        x_search      : x/c from which a blow-up is searched for
        x_reference   : x/c ahead of which the reference gradient is taken

        Returns
        -------
        dstar_repaired  : (n,) repaired array (values clipped to ≥ 0)
        i_break         : index of the first outlier point (or None if no outliers)
        '''
        n = len(dstar)
        if n < 6:
            return dstar.copy(), n-1
        grad = np.gradient(dstar, xx)
        ref = np.median(np.abs(grad[xx < x_reference])) + 1e-10
        threshold = outlier_sigma * ref
        i_break = None
        for i in np.nonzero(xx >= x_search)[0]:
            if abs(grad[i]) > threshold:
                i_break = int(i)
                break
        if i_break is None or i_break < 2:
            return dstar.copy(), n-1
        result = dstar.copy()
        dx = xx[i_break - 1] - xx[i_break - 2]
        if abs(dx) < 1e-12:
            return dstar.copy(), n-1
        slope = (dstar[i_break - 1] - dstar[i_break - 2]) / dx
        for i in range(i_break, n):
            result[i] = dstar[i_break - 1] + slope * (xx[i] - xx[i_break - 1])
        return np.maximum(result, 0.0), i_break

    @staticmethod
    def smooth_correction(x, y, D, d_end='min', shape="quadratic",
                    d_min=None, k=5, robust=False) -> Tuple[np.ndarray, bool]:
        """
        Smooth correction d(x) added to y(x), pinned at the left end and
        matching a target slope (and optionally a target value) at the right end.

        Always enforced:
            d(x[0])         = 0          # left endpoint unchanged
            (y + d)'(x[-1]) = D          # corrected curve has slope D at the right end

        The correction is a polynomial blend in the normalized coordinate
        s = (x - x0) / L, with L = x[-1] - x0. Since ds/dx = 1/L is constant, the
        right-end slope constraint holds exactly on any monotonic grid. The slope
        the correction must supply, expressed in s, is m = g * L with
        g = D - y'(x[-1]).

        Two regimes
        -----------
        1. d_end is None  -> amplitude is *not* prescribed; the original blend
        menu (`shape`) is used:
            "linear"    d = m*s            (constant slope; min bending energy)
            "quadratic" d = m*s**2 / 2     (d = d' = 0 at left)            [default]
            "cubic"     d = m*s**3 / 3     (d = d' = d'' = 0 at left)

        2. d_end is given -> a cubic Hermite blend pins the right-end *value* too:
            d(0) = 0, d'(0) = 0, d(x[-1]) = d_end, (y+d)'(x[-1]) = D
            d(s) = (3*A - m)*s**2 + (m - 2*A)*s**3,   A = d_end
        Because d' = 0 at the left, the curve eases in flatly and rises to d_end.

        Monotonicity (only meaningful in regime 2, where amplitude is fixed)
        -------------------------------------------------------------------
        The cubic is monotone on [0, 1] iff  m * (3*A - m) >= 0, i.e. d_end must
        share the sign of the end slope and satisfy |d_end| >= |m| / 3. When this
        holds, d is monotone and max|d| occurs at the right end (max|d| = |d_end|),
        so constraining the maximum is the same as setting d_end. If
        `enforce_monotonic` is True and the condition fails, a ValueError reports
        the feasible bound instead of silently returning a non-monotone curve.

        Parameters
        ----------
        x, y : ndarray
            Baseline curve; x monotonic, possibly non-uniform; same shape.
        D : float
            Target slope of (y + d) at the right endpoint.
        d_end : float, optional
            Target value of d at the right endpoint (= the maximum of d when the
            result is monotone). If None, amplitude is left free (regime 1).
        shape : {"linear", "quadratic", "cubic"}, optional
            Blend used only when d_end is None.
        d_min : float, optional
            Minimum value of d_end when d_end='min'.
        k : int, optional
            Trailing points used for the end-slope fit when robust=True.
        robust : bool, optional
            If True, estimate y'(x[-1]) from a quadratic fit over the last k points
            (better for noisy data); otherwise use np.gradient (2nd-order one-sided).

        Returns
        -------
        d : ndarray
            The correction, same shape as x. The corrected curve is y + d.
        success : bool
            True if the monotonicity condition is satisfied or not enforced; False
            if the condition is violated but not enforced (in which case a warning
            is printed and the non-monotone curve is returned).
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        L = x[-1] - x[0]

        # slope of the baseline at the right endpoint
        if robust:                                    # noisy data: local quadratic fit
            p = np.polyfit(x[-k:], y[-k:], 2)
            yp_end = np.polyval(np.polyder(p), x[-1])
        else:                                         # clean data: one-sided difference
            yp_end = np.gradient(y, x)[-1]

        g = D - yp_end                                # slope d must add at x[-1]
        m = g * L                                     # same slope in the s-coordinate
        s = (x - x[0]) / L                            # normalized coordinate in [0, 1]

        success = True
        if d_end is None:
            # --- regime 1: amplitude free, pick a blend shape ---
            if shape == "linear":
                d = m * s
            elif shape == "quadratic":
                d = 0.5 * m * s**2
            elif shape == "cubic":
                d = (m / 3.0) * s**3
            else:
                raise ValueError("shape must be 'linear', 'quadratic', or 'cubic'")
        else:
            # --- regime 2: cubic Hermite pins value (+ slope) at the right end ---
            if d_end == "min":
                # Smallest-magnitude monotone end value. Feasibility requires
                # sign(d_end)=sign(m) and |d_end| >= |m|/3, so the minimum is m/3.
                # (At this bound the cubic collapses to d = (m/3)*s**3, i.e. it is
                #  exactly the shape="cubic" blend — the critically-monotone case.)
                A = m / 3.0
                A = max(A, d_min) if d_min is not None else A
            else:
                A = float(d_end)
                if m * (3.0 * A - m) < 0.0:
                    bound = m / 3.0
                    rel = ">=" if m > 0 else "<="
                    print(
                        "[Warning] Monotonic correction infeasible: with end slope D=%g "
                        "(m = g*L = %g), d_end must satisfy d_end %s %g."
                        % (D, m, rel, bound)
                    )
                    success = False
                    
            d = (3.0 * A - m) * s**2 + (m - 2.0 * A) * s**3

        return d, success

    @staticmethod
    def correction_dstar(xx: np.ndarray, yy: np.ndarray,
                dstar: np.ndarray, AoA: float,
                te_relax: float = 0.3,
                x_blend_start: float = 0.9,
                min_delta: float = -0.01,
                upper: bool = True
                ) -> np.ndarray:
        '''
        Trailing-edge correction for displacement thickness δ*.

        Adjusts δ* near the trailing edge so that the effective upper/lower surface
        (y_eff = y ± δ*) has its slope at x = 1 equal to tan(AoA).

        Parameters
        ----------
        xx: (n,)
            x/c grid (shared for upper and lower surfaces)
        yy: (n,)
            upper/lower surface y/c coordinates
        dstar: (n,)
            δ* from IBL.run()
        AoA: float
            angle of attack (degrees)
        te_relax: float
            Under-relaxation factor for the δ* update (0 < relax ≤ 1).
            It reduces the magnitude of the TE-correction to the δ*,
            providing a systematic bias/relaxation to the TE slope correction.
            Empirically, values around 0.5 together with `NWEDGE=2` achieves good results.
        x_blend_start : float
            x/c where the correction ramp begins (default 0.8), i.e.,
            the location to start blending the TE correction with the IBL solution.
        upper : bool
            True for upper surface correction, False for lower surface.

        Returns
        -------
        dstar_corr: (n,)
            corrected upper/lower displacement thickness

        Notes
        -----
        The correction Δ is added to the effective surface definition:
        
        - y_cor = y_eff + Δ;
        - dy_cor = dy_eff + dΔ (denote d = d(·)/dx);
        - dy_cor[x=1] = target_slope;
        - dΔ = dy_cor - dy_eff
            
        where Δ is zero before x_blend_start and ramps to the correction
        needed to achieve target_slope at TE.
        
        So, we can have dΔ as a smooth function, where dΔ is zero before x_blend_start
        and ramps to `target_slope - dy_eff[x=1]` at TE.
        
        - y_eff = y ± δ*
        - y_cor = y_eff + Δ = y ± δ* + Δ
        - dstar_corr = δ* ± Δ
        '''
        if upper:
            y_eff = yy + dstar
            target_slope = np.tan(np.deg2rad(AoA))
        else:
            y_eff = - yy + dstar
            target_slope = - np.tan(np.deg2rad(AoA))

        mask = xx >= x_blend_start
        _x = xx[mask]
        _y = y_eff[mask]
        _delta, success = IBL.smooth_correction(_x, _y, target_slope, d_min=-dstar[-1]*0.5)
        if not success:
            return dstar

        delta = np.zeros_like(xx)
        delta[mask] = _delta * te_relax
        delta = np.clip(delta, min_delta, None)

        if upper:
            dstar_corr = dstar + delta
        else:
            dstar_corr = dstar + delta
            
        return dstar_corr


    # ------------------------------------------------------------------
    # Private API
    # ------------------------------------------------------------------

    def _mach_to_ue(self, M_e: np.ndarray) -> np.ndarray:
        '''
        Calculate edge velocity from Mach number via isentropic relation:
        
        u_e / u_inf = (M_e / M_inf) * sqrt( (1 + (g-1)/2 * M_inf^2)
                                            / (1 + (g-1)/2 * M_e^2  ) )
        '''
        g  = self.gamma
        m0 = self.M_inf
        return (M_e / m0) * np.sqrt(
            (1.0 + 0.5*(g-1.0)*m0**2) /
            (1.0 + 0.5*(g-1.0)*M_e**2)
        )

    @staticmethod
    def _arc_length(xx: np.ndarray,
                    yy: Optional[np.ndarray]) -> np.ndarray:
        '''
        Calculate arc length s along the surface from leading edge, using the
        x/c coordinates and optionally the y/c coordinates for improved accuracy on thick airfoils.
        If yy is None, assumes a flat plate and uses s ≈ x
        '''
        if yy is not None:
            ds = np.sqrt(np.diff(xx)**2 + np.diff(yy)**2)
        else:
            ds = np.abs(np.diff(xx))
        return np.concatenate([[0.0], np.cumsum(ds)])

    def _thwaites(self, s: np.ndarray, ue: np.ndarray):
        '''
        Calculate laminar boundary layer properties using Thwaites' method (1949).
        
        Closed-form Thwaites integral:
            θ²(s) = 0.45 ν / u_e^6 * ∫₀ˢ u_e^5 ds
        '''
        nu = self.nu

        integrand = ue**5
        integral  = np.zeros_like(s)
        for i in range(1, len(s)):
            integral[i] = (integral[i-1]
                           + 0.5*(integrand[i] + integrand[i-1])*(s[i]-s[i-1]))

        theta2 = np.maximum(0.45 * nu * integral / ue**6, 1e-30)
        theta  = np.sqrt(theta2)

        lam    = np.clip(theta**2 / nu * np.gradient(ue, s), -0.09, 0.25)
        l, H   = self._thwaites_correlations(lam)
        cf     = 2.0 * nu * l / (ue * theta + 1e-30)
        cf[0]  = cf[1]   # remove stagnation singularity (theta→0 at s=0)
        dstar  = H * theta
        return theta, H, cf, dstar, lam

    @staticmethod
    def _thwaites_correlations(lam: np.ndarray):
        '''
        White (2006) polynomial fits to Thwaites' table, valid -0.09 ≤ λ ≤ 0.25.

        l(λ): dimensionless wall shear  →  cf = 2 ν l / (u_e θ)
        H(λ): shape factor              →  δ* = H θ
        '''
        l = 0.22 + 1.402*lam + 0.018*lam / (0.107 + lam)
        z = 0.25 - lam
        H = (2.0 + 4.14*z - 83.5*z**2 + 854.0*z**3
             - 3337.0*z**4 + 4576.0*z**5)
        return l, np.clip(H, 1.0, 10.0)

    def _michel_transition(self, s: np.ndarray, ue: np.ndarray,
                           theta: np.ndarray) -> int:
        '''
        Calculate laminar-turbulent transition location using Michel's criterion (1951).
        
        Transition when Re_θ ≥ 1.174 · (1 + 22400/Re_x) · Re_x^0.46.

        Returns the first grid index where the criterion is exceeded,
        or len(s) if the boundary layer stays laminar to the trailing edge.
        '''
        nu      = self.nu
        Re_th   = ue * theta / nu
        Re_x    = np.maximum(ue * s / (nu + 1e-30), 1.0)
        Re_tr   = 1.174 * (1.0 + 22400.0 / Re_x) * Re_x**0.46

        exceed       = Re_th >= Re_tr
        exceed[:5]   = False  # ignore leading-edge singularity region

        idx = int(np.argmax(exceed))
        return idx if exceed[idx] else len(s)

    # ------------------------------------------------------------------
    # Turbulent: Head (1958)
    # ------------------------------------------------------------------

    def _head(self,
              s:         np.ndarray,
              ue:        np.ndarray,
              mach:      np.ndarray,
              theta_lam: np.ndarray,
              H_lam:     np.ndarray,
              i_tr:      int,
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        '''
        Head's entrainment method integrated from the transition station i_tr.

        Compressible von Kármán momentum integral (reference form):
            dθ/ds = cf/2 - (2 + H - Me²) · θ/u_e · du_e/ds

        The -Me² term is the compressibility correction to the effective pressure
        gradient; it reduces the streamtube-spreading rate and is O(0.5) at
        Me ≈ 0.7, so it is significant for transonic flow from pyTSFoil.

        Head's entrainment ODE (second equation):
            d(H₁θ)/ds = 0.0306 · (H₁ - 3)^{-0.6169} - (H₁θ/u_e) · du_e/ds

        Skin friction via Ludwieg-Tillmann:  cf = 0.246 · 10^{-0.678H} · Re_θ^{-0.268}
        Auxiliary relation H₁(H): Head (1958) two-branch formula.

        Compressibility (Green, Weeks & Brooman, ARC R&M 3791, Sec. 3.1): Head's
        correlations hold for the kinematic shape factor H̄, "the analogue in
        compressible flows for H at low speeds"; the shape factor H = δ*/θ in the
        momentum integral and in δ* follows from Eq. (52) with recovery factor
        r = 1 for integral quantities (Appendix A)::

            H + 1 = (H̄ + 1) · (1 + r·Me²/5)

        and the skin friction from the incompressible law by Eqs. (48)-(50)::

            Fc · cf = cf_inc(H̄, FR · Re_θ),   Fc = (1 + 0.2 Me²)^½,   FR = 1 + 0.056 Me²

        Note on second-equation choice: the modern XFOIL/Drela approach uses the
        kinetic-energy integral equation with H* instead of Head's H₁ ODE. Head's
        method is simpler and sufficient for attached/mildly separated flow. A full
        H* formulation would also include a turbulence lag equation for Cτ.
        '''
        nu     = self.nu
        H1_min = self.H1_min
        theta  = theta_lam.copy()
        H      = H_lam.copy()
        due_ds = np.gradient(ue, s)

        # Laminar cf over full array (overwritten in turbulent region below)
        lam_l = np.clip(theta_lam**2 / nu * due_ds, -0.09, 0.25)
        l, _  = self._thwaites_correlations(lam_l)
        cf    = 2.0 * nu * l / (ue * theta_lam + 1e-30)
        cf[0] = cf[1]   # remove stagnation singularity (theta→0 at s=0)

        if i_tr >= len(s) - 1:
            return theta, H, cf, H * theta

        # Turbulent domain
        s_t    = s[i_tr:]
        ue_t   = ue[i_tr:]
        due_t  = due_ds[i_tr:]
        me_t   = mach[i_tr:]          # edge Mach for compressibility correction

        _ue_f  = interp1d(s_t, ue_t,  kind='linear',
                          fill_value=(ue_t[0],  ue_t[-1]),  bounds_error=False)
        _due_f = interp1d(s_t, due_t, kind='linear',
                          fill_value=(due_t[0], due_t[-1]), bounds_error=False)
        _me_f  = interp1d(s_t, me_t,  kind='linear',
                          fill_value=(me_t[0],  me_t[-1]),  bounds_error=False)

        th0   = float(theta_lam[i_tr])
        H0    = 1.4                         # canonical turbulent starting value
        H1_0  = self._H_to_H1(H0)
        y0    = [th0, H1_0 * th0]

        def rhs(t, y):
            th, H1th = y
            th    = max(min(th, 1.0), 1e-10)   # momentum thickness bounded: (0,1] chord
            H1    = max(H1th / th, 3.01)
            _Hk   = self._H1_to_H(max(H1, H1_min))
            _ue   = float(_ue_f(t))
            _due  = float(_due_f(t))
            _Me   = float(_me_f(t))
            _H    = self._compressible_H(_Hk, _Me)
            _cf   = self._compressible_cf(_Hk, _ue * th / nu, _Me)
            # Compressible von Kármán: (2 + H - Me²) instead of (2 + H)
            dth   = 0.5*_cf - (_H + 2.0 - _Me**2)*th/(_ue+1e-30)*_due
            # Head entrainment: d(θH₁)/ds = F(H₁) − (θH₁/ue)·due/ds
            dH1th = 0.0306 * (H1 - 3.0)**(-0.6169) - H1th * _due / (_ue + 1e-30)
            return [dth, dH1th]

        sol = solve_ivp(rhs, [s_t[0], s_t[-1]], y0,
                        method='RK45', t_eval=s_t,
                        rtol=1e-5, atol=1e-9)

        if sol.success:
            th_t, H1th_t = sol.y[0], sol.y[1]
        else:
            warnings.warn("Head ODE did not converge; falling back to forward Euler.")
            th_t, H1th_t = self._head_euler(s_t, ue_t, due_t, me_t, th0, H1_0, nu, H1_min)

        th_t   = np.maximum(th_t, 1e-10)
        H1_t   = np.maximum(H1th_t / th_t, H1_min)
        Hk_t   = np.vectorize(self._H1_to_H)(H1_t)
        H_t    = self._compressible_H(Hk_t, me_t)
        cf_t   = np.vectorize(self._compressible_cf)(Hk_t, ue_t * th_t / nu, me_t)

        theta[i_tr:] = th_t
        H[i_tr:]     = H_t
        cf[i_tr:]    = cf_t
        return theta, H, cf, H * theta

    @staticmethod
    def _head_euler(s, ue, due_ds, me, theta0, H1_0, nu, H1_min=3.01):
        '''Forward-Euler fallback for Head's ODE (used when RK45 fails).'''
        n     = len(s)
        th    = np.zeros(n);  th[0]   = theta0
        H1th  = np.zeros(n);  H1th[0] = H1_0 * theta0
        for i in range(n - 1):
            ds    = s[i+1] - s[i]
            H1    = max(H1th[i] / th[i], 3.01)
            _Hk   = IBL._H1_to_H(max(H1, H1_min))
            _H    = IBL._compressible_H(_Hk, me[i])
            _cf   = IBL._compressible_cf(_Hk, ue[i] * th[i] / nu, me[i])
            th[i+1]   = max(th[i] + ds*(0.5*_cf
                            - (_H + 2.0 - me[i]**2)*th[i]/(ue[i]+1e-30)*due_ds[i]),
                            1e-10)
            H1th[i+1] = H1th[i] + ds * (0.0306*(H1 - 3.0)**(-0.6169)
                        - H1th[i] * due_ds[i] / (ue[i] + 1e-30))
        return th, H1th

    @staticmethod
    def _H_to_H1(H: float) -> float:
        '''
        Calculate Head's auxiliary variable H₁ from shape factor H (Head 1958).
        '''
        
        H = max(H, 1.05)
        if H < 1.6:
            return 3.3 + 0.8234 * (H - 1.1)**(-1.287)
        return 3.3 + 1.5501 * (H - 0.6778)**(-3.064)

    @staticmethod
    def _H1_to_H(H1: float) -> float:
        '''
        Calculate shape factor H from Head's auxiliary variable H₁ (Head 1958).
        '''
        H1    = max(H1, 3.01)
        dH1   = max(H1 - 3.3, 1e-6)
        # Branch 1: H < 1.6
        H_b1  = 1.1 + (0.8234 / dH1)**(1.0 / 1.287)
        if H_b1 <= 1.6:
            return max(H_b1, 1.05)
        # Branch 2: H ≥ 1.6
        return max(0.6778 + (1.5501 / dH1)**(1.0 / 3.064), 1.05)

    @staticmethod
    def _compressible_H(H_kinematic, Me):
        '''
        Calculate the shape factor H = δ*/θ from the kinematic shape factor H̄
        (Green et al. R&M 3791 Eq. 52, recovery factor r = 1):

        H = (H̄ + 1) · (1 + Me²/5) - 1
        '''
        return (H_kinematic + 1.0) * (1.0 + 0.2*np.asarray(Me)**2) - 1.0

    @staticmethod
    def _compressible_cf(H_kinematic: float, Re_theta: float, Me: float) -> float:
        '''
        Calculate the compressible skin friction from Ludwieg-Tillmann by the
        transformation of Green et al. R&M 3791 Eqs. (48)-(50):

        Fc · cf = cf_LT(H̄, FR · Re_θ),  Fc = (1 + 0.2 Me²)^½,  FR = 1 + 0.056 Me²
        '''
        Fc = np.sqrt(1.0 + 0.2*Me**2)
        FR = 1.0 + 0.056*Me**2
        return IBL._ludwieg_tillmann(H_kinematic, FR * Re_theta) / Fc

    @staticmethod
    def _ludwieg_tillmann(H: float, Re_theta: float) -> float:
        '''
        Calculate turbulent skin friction coefficient using Ludwieg-Tillmann (1950) formula:
        
        cf = 0.246 · 10^{-0.678 H} · Re_θ^{-0.268}
        '''
        Re_theta = min(max(Re_theta, 10.0), 1e10)
        return 0.246 * 10.0**(-0.678 * H) * Re_theta**(-0.268)
