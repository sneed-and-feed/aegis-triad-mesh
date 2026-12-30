#![forbid(unsafe_code)]

//! Hardware-constant-time, zero-float, 64-byte-aligned 8-shell Littlewood-Paley
//! chiral dyadic cascade kernel (`ChiralDyadicCell64`), $\mathbb{T}^2$ helical phase
//! oscillator (`HelicalPhaseT2`), and 64-byte-aligned fixed-capacity bank
//! (`ChiralDyadicArena64`).
//!
//! All arithmetic uses pure integer fixed-point math (`Q16.16` amplitudes, `Q0.12`
//! rotor/viscosity rates) with zero `idiv` instructions in the hot loop, zero
//! floating-point ops, and deterministic execution across all targets.

use serde::{Deserialize, Serialize};

/// Size in bytes of a single `ChiralDyadicCell64` (one 64-byte cache line).
pub const CHIRAL_CELL_BYTES: usize = 64;

/// Required alignment in bytes of `ChiralDyadicCell64` and `ChiralDyadicArena64`.
pub const CHIRAL_CELL_ALIGN: usize = 64;

/// 64-bit unsigned optimization barrier preventing LLVM's `X86CmovConverterPass` from
/// converting constant-time bitwise masks into data-dependent conditional branches.
/// Disabled under Kani so CBMC verifies pure bit-vector arithmetic directly.
#[allow(unexpected_cfgs)]
#[inline(always)]
#[must_use]
fn ct_barrier_u64(v: u64) -> u64 {
    #[cfg(not(kani))]
    {
        core::hint::black_box(v)
    }
    #[cfg(kani)]
    {
        v
    }
}

/// 64-bit signed optimization barrier paired with [`ct_barrier_u64`].
#[allow(unexpected_cfgs)]
#[inline(always)]
#[must_use]
fn ct_barrier_i64(v: i64) -> i64 {
    #[cfg(not(kani))]
    {
        core::hint::black_box(v)
    }
    #[cfg(kani)]
    {
        v
    }
}

/// Branchless signed less-than mask: returns `-1i64` if `a < b`, else `0i64`,
/// with zero arithmetic overflow across the full `i64` domain.
#[inline(always)]
#[must_use]
fn ct_lt_mask_i64(a: i64, b: i64) -> i64 {
    let diff = a.wrapping_sub(b);
    let xor = a ^ b;
    let msb = (xor & a) | ((!xor) & diff);
    ct_barrier_i64(msb >> 63)
}

/// Branchless unsigned less-than mask: returns `u64::MAX` if `a < b`, else `0u64`.
#[inline(always)]
#[must_use]
fn ct_lt_mask_u64(a: u64, b: u64) -> u64 {
    let borrow_msb = ((!a) & b) | (((!a) | b) & a.wrapping_sub(b));
    ct_barrier_u64(((borrow_msb as i64) >> 63) as u64)
}

/// Branchless saturating unsigned subtraction `a.saturating_sub(b)`.
#[inline(always)]
#[must_use]
fn ct_sub_sat_u64(a: u64, b: u64) -> u64 {
    let lt = ct_lt_mask_u64(a, b);
    a.wrapping_sub(b) & !lt
}

/// Branchless unsigned minimum `min(a, b)`.
#[inline(always)]
#[must_use]
fn ct_min_u64(a: u64, b: u64) -> u64 {
    let lt = ct_lt_mask_u64(a, b);
    (a & lt) | (b & !lt)
}

/// Branchless truncating-toward-zero arithmetic right shift by `K` bits (`v / 2^K`).
/// Eliminates two's-complement negative floor stalls using pure ALU ops.
#[inline(always)]
#[must_use]
pub const fn ct_trunc_shr<const K: u32>(v: i64) -> i64 {
    let bias = (v >> 63) & ((1i64 << K) - 1);
    v.wrapping_add(bias) >> K
}

/// Single Newton-Raphson reciprocal refinement step in `Q54` for `d in [2^24, 2^25]`.
#[inline(always)]
#[must_use]
pub const fn nr_step_q54(d: u32, r: u32) -> u32 {
    let p = (((d as u64) * (r as u64) + 0x00FF_FFFFu64) >> 24) as u32;
    let q = 0x8000_0000u32 - p;
    (((r as u64) * (q as u64)) >> 30) as u32
}

/// Branchless +1 ULP polish: increments `r` iff `d * (r + 1) <= 2^54`.
#[inline(always)]
#[must_use]
fn ct_recip_polish_step(d: u32, r: u32) -> u32 {
    let next_r = (r as u64) + 1;
    let prod = (d as u64) * next_r;
    // `lt = u64::MAX` iff `2^54 < prod`, so `!lt = u64::MAX` iff `prod <= 2^54`.
    let le_mask = !ct_lt_mask_u64(1u64 << 54, prod);
    (r as u64 + (1u64 & le_mask)) as u32
}

/// Single-octave exact reciprocal: returns `floor(2^54 / d)` with 0 ULP error across
/// all `16,777,217` integers `d in [2^24, 2^25]`, guaranteeing `d * r <= 2^54` and exact
/// identity/90-degree rotations at `w = 0, ±4096`. Zero loops, zero branches, zero `idiv`.
#[inline(always)]
#[must_use]
pub fn ct_recip_octave_q54(d: u32) -> u32 {
    let r0 = 1_515_870_810u32 - (((505_290_270u64 * (d as u64)) >> 24) as u32);
    let r1 = nr_step_q54(d, r0);
    let r2 = nr_step_q54(d, r1);
    let r3 = nr_step_q54(d, r2);
    let r4 = ct_recip_polish_step(d, r3);
    ct_recip_polish_step(d, r4)
}

/// 8-shell Littlewood-Paley chiral dyadic cascade cell occupying exactly one
/// 64-byte cache line (`2 x 32 B`, aligned for 128-bit/256-bit SIMD lanes).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChiralDyadicCell64 {
    /// 32 B (2 x v128 i32x4): Homochiral / coherent upscale lane (Q16.16)
    pub u_plus: [i32; 8],
    /// 32 B (2 x v128 i32x4): Heterochiral / high-k churn lane (Q16.16)
    pub u_minus: [i32; 8],
}

const _: () = {
    assert!(core::mem::size_of::<ChiralDyadicCell64>() == CHIRAL_CELL_BYTES);
    assert!(core::mem::align_of::<ChiralDyadicCell64>() == CHIRAL_CELL_ALIGN);
};

impl ChiralDyadicCell64 {
    /// All-zero quiescent cell.
    pub const ZERO: Self = Self {
        u_plus: [0; 8],
        u_minus: [0; 8],
    };

    /// Branchless constant-time absolute value `|x|` as `u64`, exact for all `i32`
    /// including `i32::MIN`.
    #[inline(always)]
    #[must_use]
    pub const fn ct_abs_u64(x: i32) -> u64 {
        let v = x as i64;
        let m = v >> 63;
        ((v ^ m) - m) as u64
    }

    /// Branchless constant-time clamp of `v` into `[lo, hi]` (assumes `lo <= hi`),
    /// overflow-free across the full `i64` domain and hardened against cmov-to-branch lowering.
    #[inline(always)]
    #[must_use]
    pub fn ct_clamp_i64(v: i64, lo: i64, hi: i64) -> i64 {
        let lt_lo = ct_lt_mask_i64(v, lo);
        let v1 = (lo & lt_lo) | (v & !lt_lo);
        let gt_hi = ct_lt_mask_i64(hi, v1);
        (hi & gt_hi) | (v1 & !gt_hi)
    }

    /// Alias for [`Self::ct_clamp_i64`].
    #[inline(always)]
    #[must_use]
    pub fn clamp_i64(v: i64, lo: i64, hi: i64) -> i64 {
        Self::ct_clamp_i64(v, lo, hi)
    }

    /// Branchless truncating-toward-zero arithmetic right shift by `K` bits (`v / 2^K`).
    #[inline(always)]
    #[must_use]
    pub const fn ct_trunc_shr<const K: u32>(v: i64) -> i64 {
        ct_trunc_shr::<K>(v)
    }

    /// Branchless truncating-toward-zero division by 4096 (`prod / 4096`),
    /// eliminating two's-complement `-1` negative floor stalls.
    #[inline(always)]
    #[must_use]
    pub const fn ct_div_pow2_12(prod: i64) -> i64 {
        ct_trunc_shr::<12>(prod)
    }

    /// Single Newton-Raphson reciprocal step in `Q54` for `d in [2^24, 2^25]`.
    #[inline(always)]
    #[must_use]
    pub const fn nr_step_q54(d: u32, r: u32) -> u32 {
        nr_step_q54(d, r)
    }

    /// Single-octave exact reciprocal `floor(2^54 / d)` for `d in [2^24, 2^25]`.
    #[inline(always)]
    #[must_use]
    pub fn ct_recip_octave_q54(d: u32) -> u32 {
        ct_recip_octave_q54(d)
    }

    /// Hardware-constant-time signed truncating division `num / denom`
    /// for `denom in [2^24, 2^25]` and `|num| / denom < 2^32`.
    /// Zero `idiv` instructions, zero data-dependent branches (mask hardened via
    /// [`ct_barrier_u64`]), and bit-exact parity with `num / denom`.
    #[inline(always)]
    #[must_use]
    pub fn ct_sdiv_q32(num: i64, denom: i64) -> i64 {
        let sign = ct_barrier_i64(num >> 63);
        let abs_num = (num ^ sign).wrapping_sub(sign) as u64;
        let d = denom as u64;

        let mut rem = abs_num;
        let mut q = 0u64;
        let mut step = 0u32;
        while step < 32 {
            let bit = 31 - step;
            let shifted_d = d << bit;
            let borrow = rem.wrapping_sub(shifted_d) >> 63;
            let keep = 1u64 - borrow;
            let mask = ct_barrier_u64(0u64.wrapping_sub(keep));
            rem = rem.wrapping_sub(shifted_d & mask);
            q |= (1u64 << bit) & mask;
            step += 1;
        }

        let qi = q as i64;
        (qi ^ sign).wrapping_sub(sign)
    }

    /// Discrete Besov $B^s_{\infty, 1}$ peak norm (`s_shift` clamped to `0..=2`):
    /// `sum_{n=0..7} 2^(s*n) * (|u_n^+| + |u_n^-|)`.
    #[inline]
    #[must_use]
    pub fn besov_peak_norm(&self, s_shift: u32) -> u64 {
        let s = ct_min_u64(s_shift as u64, 2) as u32;
        let mut acc = 0u64;
        let mut n = 0usize;
        while n < 8 {
            let shell_l1 = Self::ct_abs_u64(self.u_plus[n]) + Self::ct_abs_u64(self.u_minus[n]);
            acc += shell_l1 << (s * (n as u32));
            n += 1;
        }
        acc
    }

    /// Unweighted $\ell^1$ norm of the homochiral lane (`u_plus`).
    #[inline]
    #[must_use]
    pub const fn homochiral_norm(&self) -> u64 {
        let mut acc = 0u64;
        let mut n = 0usize;
        while n < 8 {
            acc += Self::ct_abs_u64(self.u_plus[n]);
            n += 1;
        }
        acc
    }

    /// Unweighted $\ell^1$ norm of the heterochiral lane (`u_minus`).
    #[inline]
    #[must_use]
    pub const fn heterochiral_norm(&self) -> u64 {
        let mut acc = 0u64;
        let mut n = 0usize;
        while n < 8 {
            acc += Self::ct_abs_u64(self.u_minus[n]);
            n += 1;
        }
        acc
    }

    /// Exact squared $\ell^2$ energy `sum_{n=0..7} ((u_n^+)^2 + (u_n^-)^2)` in `u128`.
    #[inline]
    #[must_use]
    pub const fn l2_energy_u128(&self) -> u128 {
        let mut acc = 0u128;
        let mut n = 0usize;
        while n < 8 {
            let up = self.u_plus[n] as i128;
            let um = self.u_minus[n] as i128;
            acc += (up * up) as u128;
            acc += (um * um) as u128;
            n += 1;
        }
        acc
    }

    /// Signed Q16.16 chirality index in `[-65536, +65536]`:
    /// `((homochiral_norm - heterochiral_norm) << 16) / (homochiral_norm + heterochiral_norm)`.
    /// Returns `+65536` for purely homochiral cascades, `-65536` for purely heterochiral
    /// churn, and `0` for quiescent or balanced cells.
    #[inline]
    #[must_use]
    pub const fn chirality_index_q16(&self) -> i32 {
        let plus = self.homochiral_norm() as i128;
        let minus = self.heterochiral_norm() as i128;
        let total = plus + minus;
        if total == 0 {
            return 0;
        }
        let num = (plus - minus) << 16;
        (num / total) as i32
    }

    /// Maps an inter-event time delta `dt_ns` (nanoseconds) onto a dyadic wavenumber
    /// shell index `0..=7`:
    /// - `7`: `<= 10 us` (ultrafast microsecond burst / quote-stuffing)
    /// - `6`: `<= 50 us`
    /// - `5`: `<= 200 us` (`100 us` band)
    /// - `4`: `<= 1 ms` (`1 ms` band)
    /// - `3`: `<= 5 ms`
    /// - `2`: `<= 25 ms`
    /// - `1`: `<= 100 ms`
    /// - `0`: `> 100 ms` (macro / secular horizon)
    #[inline]
    #[must_use]
    pub const fn shell_for_dt_ns(dt_ns: u64) -> usize {
        if dt_ns <= 10_000 {
            7
        } else if dt_ns <= 50_000 {
            6
        } else if dt_ns <= 200_000 {
            5
        } else if dt_ns <= 1_000_000 {
            4
        } else if dt_ns <= 5_000_000 {
            3
        } else if dt_ns <= 25_000_000 {
            2
        } else if dt_ns <= 100_000_000 {
            1
        } else {
            0
        }
    }

    /// Injects a signed Q16.16 delta at the dyadic horizon shell corresponding to `dt_ns`.
    /// Causal / persistent executions accumulate in the homochiral lane (`u_plus`);
    /// transient cancellations / non-causal churn accumulate in the heterochiral lane (`u_minus`).
    #[inline]
    pub fn inject_horizon_delta(
        &mut self,
        dt_ns: u64,
        signed_delta_q16: i32,
        is_causal_execution: bool,
    ) {
        let shell = Self::shell_for_dt_ns(dt_ns);
        if is_causal_execution {
            self.u_plus[shell] = self.u_plus[shell].saturating_add(signed_delta_q16);
        } else {
            self.u_minus[shell] = self.u_minus[shell].saturating_add(signed_delta_q16);
        }
    }

    /// Overflow-free, `idiv`-free, loop-free constant-time rational Cayley `SO(2)` rotor for
    /// `w_q12 in [-4096, 4096]`, backed by exact single-octave Newton-Raphson reciprocal
    /// [`ct_recip_octave_q54`] and shared `Q30` `(c_q30, s_q30)` rotor coefficients.
    ///
    /// Unbounded invariant:
    /// `(x' as i128)^2 + (y' as i128)^2 <= (x as i128)^2 + (y as i128)^2`
    /// for all `(x, y, w_q12) in i32^3`.
    #[inline(always)]
    #[must_use]
    pub fn cayley_so2_q12(x: i32, y: i32, w_q12: i32) -> (i32, i32) {
        let w = Self::ct_clamp_i64(w_q12 as i64, -4096, 4096) as i32;
        let w2 = (w * w) as u32;
        let d = (1u32 << 24) + w2;
        let r = ct_recip_octave_q54(d);
        let n1 = (1u32 << 24) - w2;
        let n2 = 8192 * w;
        let c_q30 = (((n1 as u64) * (r as u64)) >> 24) as i32;
        let s_q30 = ct_trunc_shr::<24>((n2 as i64) * (r as i64)) as i32;
        let vx = (c_q30 as i64) * (x as i64) - (s_q30 as i64) * (y as i64);
        let vy = (s_q30 as i64) * (x as i64) + (c_q30 as i64) * (y as i64);
        let qx = ct_trunc_shr::<30>(vx);
        let qy = ct_trunc_shr::<30>(vy);
        let nx = Self::ct_clamp_i64(qx, i32::MIN as i64, i32::MAX as i64) as i32;
        let ny = Self::ct_clamp_i64(qy, i32::MIN as i64, i32::MAX as i64) as i32;
        (nx, ny)
    }

    /// Pure scale-dependent viscous damping stage using truncating `/ 4096` arithmetic.
    #[inline]
    pub fn viscous_damp(&mut self, nu_q12: u16) {
        let nu = Self::ct_clamp_i64(nu_q12 as i64, 0, 4096);
        let mut j = 0usize;
        while j < 8 {
            let shift = if j < 5 { j } else { 5 };
            let damp_q12 = Self::ct_clamp_i64(nu << shift, 0, 4096);
            let keep_q12 = 4096 - damp_q12;
            self.u_plus[j] = Self::ct_div_pow2_12((self.u_plus[j] as i64) * keep_q12) as i32;
            self.u_minus[j] = Self::ct_div_pow2_12((self.u_minus[j] as i64) * keep_q12) as i32;
            j += 1;
        }
    }

    /// One chiral dyadic cascade + Besov $B^0_{\infty,1}$ Banach surge-damping step.
    pub fn step(&mut self, nu_base_q12: u16, besov_cap: u64, pitch_q12: u16) {
        let pitch = Self::ct_clamp_i64(pitch_q12 as i64, 0, 4096);
        let fwd_bias = 4096 - pitch;

        // 1. Heterochiral forward cascade pairs: (u_plus[n], u_minus[n + 1]) driven by u_minus[n]
        let mut n = 0usize;
        while n < 7 {
            let sh = if n < 4 { n } else { 4 };
            let raw_rate = ((((self.u_minus[n] as i64) >> 10) * fwd_bias) >> 12) << sh;
            let rate = Self::ct_clamp_i64(raw_rate, -4096, 4096) as i32;
            let (up, um_next) = Self::cayley_so2_q12(self.u_plus[n], self.u_minus[n + 1], rate);
            self.u_plus[n] = up;
            self.u_minus[n + 1] = um_next;
            n += 1;
        }

        // 2. Homochiral inverse cascade pairs: (u_plus[idx], u_plus[idx + 1]) driven by u_plus[idx + 1]
        let mut k = 7usize;
        while k > 0 {
            let idx = k - 1;
            let sh = if idx < 4 { idx } else { 4 };
            let raw_rate = -(((((self.u_plus[idx + 1] as i64) >> 10) * pitch) >> 12) << sh);
            let rate = Self::ct_clamp_i64(raw_rate, -4096, 4096) as i32;
            let (up_lo, up_hi) = Self::cayley_so2_q12(self.u_plus[idx], self.u_plus[idx + 1], rate);
            self.u_plus[idx] = up_lo;
            self.u_plus[idx + 1] = up_hi;
            k -= 1;
        }

        // 3. Besov B^0_{infty,1} surge viscosity (activates smoothly above besov_cap)
        let peak = self.besov_peak_norm(0);
        let excess = ct_sub_sat_u64(peak, besov_cap) >> 14;
        let clamped_excess = ct_min_u64(excess, 64);
        let surge = clamped_excess * clamped_excess;
        let nu_total = (nu_base_q12 as u64) + surge;
        let nu_q12 = ct_min_u64(nu_total, 4096) as u16;
        self.viscous_damp(nu_q12);
    }
}

/// Branchless, trig-free $\mathbb{T}^2$ toroidal/poloidal helical phase oscillator.
///
/// Angles are represented as modular `u16` turns (`65536 = 2*pi`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelicalPhaseT2 {
    /// Toroidal phase angle in modular `Q0.16` turns.
    pub theta_tor: u16,
    /// Poloidal phase angle in modular `Q0.16` turns.
    pub theta_pol: u16,
}

impl HelicalPhaseT2 {
    /// Zero phase `(0, 0)`.
    pub const ZERO: Self = Self {
        theta_tor: 0,
        theta_pol: 0,
    };

    /// Creates a new phase state on $\mathbb{T}^2$.
    #[inline(always)]
    pub const fn new(theta_tor: u16, theta_pol: u16) -> Self {
        Self {
            theta_tor,
            theta_pol,
        }
    }

    /// Advances the toroidal and poloidal angles modulo `2^16`.
    #[inline(always)]
    pub fn advance(&mut self, d_tor: u16, d_pol: u16) {
        self.theta_tor = self.theta_tor.wrapping_add(d_tor);
        self.theta_pol = self.theta_pol.wrapping_add(d_pol);
    }

    /// Advances along a `(p, q)` torus winding by `step` ticks.
    #[inline(always)]
    pub fn advance_winding(&mut self, step: u16, p: u16, q: u16) {
        self.theta_tor = self.theta_tor.wrapping_add(step.wrapping_mul(p));
        self.theta_pol = self.theta_pol.wrapping_add(step.wrapping_mul(q));
    }

    /// Modular helical phase difference `theta_tor - theta_pol`.
    #[inline(always)]
    pub const fn phase_diff(&self) -> u16 {
        self.theta_tor.wrapping_sub(self.theta_pol)
    }

    /// Branchless, trig-free triangular-wave cascade pitch in `0..=4096` (`Q0.12`).
    ///
    /// Maps `phase_diff == 0 -> 0`, `16384 -> 2048`, `32768 -> 4096`, `49152 -> 2048`.
    #[inline(always)]
    pub const fn pitch_q12(&self) -> u16 {
        let phi = self.phase_diff();
        let sign = ((phi as i16) >> 15) as u16;
        let folded = (phi ^ sign) as u32 + (sign & 1) as u32;
        (folded >> 3) as u16
    }
}

/// Fixed-capacity, 64-byte-aligned bank of `N` `ChiralDyadicCell64` instances.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChiralDyadicArena64<const N: usize> {
    cells: [ChiralDyadicCell64; N],
    step_counter: u64,
}

impl<const N: usize> ChiralDyadicArena64<N> {
    /// Creates a zero-initialized 64-byte-aligned bank of `N` cells.
    pub const fn new() -> Self {
        Self {
            cells: [ChiralDyadicCell64::ZERO; N],
            step_counter: 0,
        }
    }

    /// Number of cells in this bank.
    #[inline(always)]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Total in-memory size of this bank in bytes.
    #[inline(always)]
    pub const fn byte_len(&self) -> usize {
        core::mem::size_of::<Self>()
    }

    /// Verifies runtime 64-byte cache-line alignment of the bank and every cell.
    #[inline]
    pub fn is_64b_aligned(&self) -> bool {
        let base_ok = ((self as *const Self) as usize).is_multiple_of(CHIRAL_CELL_ALIGN);
        base_ok
            && self.cells.iter().all(|c| {
                ((c as *const ChiralDyadicCell64) as usize).is_multiple_of(CHIRAL_CELL_ALIGN)
            })
    }

    /// Returns a shared reference to cell `idx`, if in bounds.
    #[inline]
    pub fn cell(&self, idx: usize) -> Option<&ChiralDyadicCell64> {
        self.cells.get(idx)
    }

    /// Returns a mutable reference to cell `idx`, if in bounds.
    #[inline]
    pub fn cell_mut(&mut self, idx: usize) -> Option<&mut ChiralDyadicCell64> {
        self.cells.get_mut(idx)
    }

    /// Returns a slice over all cells in the bank.
    #[inline]
    pub fn cells(&self) -> &[ChiralDyadicCell64; N] {
        &self.cells
    }

    /// Returns a mutable slice over all cells in the bank.
    #[inline]
    pub fn cells_mut(&mut self) -> &mut [ChiralDyadicCell64; N] {
        &mut self.cells
    }

    /// Resets every cell to `ChiralDyadicCell64::ZERO` and zeroes the step counter.
    pub fn reset(&mut self) {
        self.cells.fill(ChiralDyadicCell64::ZERO);
        self.step_counter = 0;
    }

    /// Number of `step_all` invocations since construction or last `reset`.
    #[inline(always)]
    pub const fn step_counter(&self) -> u64 {
        self.step_counter
    }

    /// Advances every cell in the bank by one chiral dyadic Besov step.
    pub fn step_all(&mut self, nu_base_q12: u16, besov_cap: u64, pitch_q12: u16) {
        for cell in &mut self.cells {
            cell.step(nu_base_q12, besov_cap, pitch_q12);
        }
        self.step_counter = self.step_counter.saturating_add(1);
    }

    /// Maximum Besov $B^s_{\infty, 1}$ peak norm across all cells in the bank.
    pub fn max_besov_peak_norm(&self, s_shift: u32) -> u64 {
        let mut max_norm = 0u64;
        for cell in &self.cells {
            let norm = cell.besov_peak_norm(s_shift);
            if norm > max_norm {
                max_norm = norm;
            }
        }
        max_norm
    }

    /// Aggregate exact $\ell^2$ energy across all cells in the bank.
    pub fn total_l2_energy_u128(&self) -> u128 {
        let mut total = 0u128;
        for cell in &self.cells {
            total = total.saturating_add(cell.l2_energy_u128());
        }
        total
    }
}

impl<const N: usize> Default for ChiralDyadicArena64<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_alignment_exact() {
        assert_eq!(core::mem::size_of::<ChiralDyadicCell64>(), 64);
        assert_eq!(core::mem::align_of::<ChiralDyadicCell64>(), 64);
        let arena: Box<ChiralDyadicArena64<8>> = Box::default();
        assert!(arena.is_64b_aligned());
        assert_eq!(arena.capacity(), 8);
        assert!(arena.byte_len() >= 8 * 64);
    }

    #[test]
    fn ct_primitives_exact_on_extremes() {
        assert_eq!(ChiralDyadicCell64::ct_abs_u64(0), 0);
        assert_eq!(ChiralDyadicCell64::ct_abs_u64(1), 1);
        assert_eq!(ChiralDyadicCell64::ct_abs_u64(-1), 1);
        assert_eq!(ChiralDyadicCell64::ct_abs_u64(i32::MAX), i32::MAX as u64);
        assert_eq!(ChiralDyadicCell64::ct_abs_u64(i32::MIN), 1u64 << 31);

        assert_eq!(
            ChiralDyadicCell64::ct_clamp_i64(i64::MIN, -4096, 4096),
            -4096
        );
        assert_eq!(
            ChiralDyadicCell64::ct_clamp_i64(i64::MAX, -4096, 4096),
            4096
        );
        assert_eq!(ChiralDyadicCell64::ct_clamp_i64(123, -4096, 4096), 123);
        assert_eq!(
            ChiralDyadicCell64::ct_clamp_i64(i64::MIN, i64::MIN, i64::MAX),
            i64::MIN
        );
        assert_eq!(
            ChiralDyadicCell64::ct_clamp_i64(i64::MAX, i64::MIN, i64::MAX),
            i64::MAX
        );

        for v in [
            -8193i64, -8192, -8191, -4097, -4096, -4095, -1, 0, 1, 4095, 4096, 4097, 8192,
        ] {
            assert_eq!(ChiralDyadicCell64::ct_div_pow2_12(v), v / 4096);
        }
    }

    #[test]
    fn ct_sdiv_q32_matches_builtin_division_across_domain() {
        let denoms = [1i64 << 24, (1i64 << 24) + 1_234_567, 1i64 << 25];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for &d in &denoms {
            // Corner magnitudes up to floor(sqrt(2) * 2^31) * d
            let max_q: i64 = 3_037_000_499;
            for q_target in [
                0i64,
                1,
                -1,
                42,
                -42,
                i32::MAX as i64,
                i32::MIN as i64,
                max_q,
                -max_q,
            ] {
                for rem_off in [0i64, 1, d - 1] {
                    let num = if q_target >= 0 {
                        q_target * d + rem_off
                    } else {
                        q_target * d - rem_off
                    };
                    if num.unsigned_abs() / (d as u64) < (1u64 << 32) {
                        assert_eq!(
                            ChiralDyadicCell64::ct_sdiv_q32(num, d),
                            num / d,
                            "mismatch for num={num}, denom={d}"
                        );
                    }
                }
            }
            for _ in 0..512 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let q = (state >> 33) as i64; // 0..2^31
                let signed_q = if (state & 1) == 0 { q } else { -q };
                let num = signed_q * d + ((state >> 8) as i64 % d);
                assert_eq!(ChiralDyadicCell64::ct_sdiv_q32(num, d), num / d);
            }
        }
    }

    #[test]
    fn ct_recip_octave_q54_boundary_and_identity_exact() {
        // Exact endpoints and midpoint
        for d in [
            1u32 << 24,
            (1u32 << 24) + 1,
            (1u32 << 24) + (1u32 << 23),
            (1u32 << 25) - 1,
            1u32 << 25,
        ] {
            let expected = ((1u64 << 54) / (d as u64)) as u32;
            let actual = ct_recip_octave_q54(d);
            assert_eq!(actual, expected, "ct_recip_octave_q54 mismatch at d={d}");
            assert!((d as u64) * (actual as u64) <= (1u64 << 54));
        }
        // Exact identity at w = 0 and exact 90-degree rotation at w = +/-4096
        for &(x, y) in &[
            (1, 0),
            (0, 1),
            (-1, 0),
            (123_456, -789_012),
            (i32::MAX, i32::MIN),
        ] {
            assert_eq!(ChiralDyadicCell64::cayley_so2_q12(x, y, 0), (x, y));
        }
        assert_eq!(
            ChiralDyadicCell64::cayley_so2_q12(123_456, -789_012, 4096),
            (789_012, 123_456)
        );
        assert_eq!(
            ChiralDyadicCell64::cayley_so2_q12(123_456, -789_012, -4096),
            (-789_012, -123_456)
        );
        assert_eq!(ChiralDyadicCell64::cayley_so2_q12(1, 0, 0), (1, 0));
        assert_eq!(ChiralDyadicCell64::cayley_so2_q12(0, 1, 4096), (-1, 0));
        assert_eq!(ChiralDyadicCell64::cayley_so2_q12(1, 0, -4096), (0, -1));
    }

    #[cfg(not(miri))]
    #[test]
    fn ct_recip_octave_q54_exhaustive_0_ulp() {
        let mut max_nr3_err = 0u64;
        for d in (1u32 << 24)..=(1u32 << 25) {
            let expected = (1u64 << 54) / (d as u64);
            let r0 = 1_515_870_810u32 - (((505_290_270u64 * (d as u64)) >> 24) as u32);
            let r1 = nr_step_q54(d, r0);
            let r2 = nr_step_q54(d, r1);
            let r3 = nr_step_q54(d, r2);
            assert!(
                (r3 as u64) <= expected,
                "r3 overestimated at d={d}: r3={r3} > expected={expected}"
            );
            let err = expected - (r3 as u64);
            if err > max_nr3_err {
                max_nr3_err = err;
            }
            assert!(err <= 2, "r3 error exceeded 2 ULP at d={d}: err={err}");
            let exact = ct_recip_octave_q54(d) as u64;
            assert_eq!(
                exact, expected,
                "ct_recip_octave_q54 != floor(2^54 / d) at d={d}"
            );
        }
        assert!(max_nr3_err <= 2);
    }

    #[test]
    fn cayley_so2_corner_inputs_never_overflow_and_preserve_l2() {
        let corners = [
            (0i32, i32::MIN, 4096i32),
            (i32::MIN, 0, -4096),
            (i32::MIN, i32::MIN, 1697),
            (i32::MIN, i32::MAX, -1697),
            (i32::MAX, i32::MAX, 4096),
            (i32::MAX, i32::MIN, 2048),
            (100_000, -250_000, 1024),
        ];
        for (x, y, w) in corners {
            let (nx, ny) = ChiralDyadicCell64::cayley_so2_q12(x, y, w);
            let e_before = (x as i128) * (x as i128) + (y as i128) * (y as i128);
            let e_after = (nx as i128) * (nx as i128) + (ny as i128) * (ny as i128);
            assert!(
                e_after <= e_before,
                "L2 grew for ({x},{y},{w}) -> ({nx},{ny}): {e_after} > {e_before}"
            );
        }
    }

    #[test]
    fn viscous_damp_eliminates_negative_floor_stall() {
        let mut cell = ChiralDyadicCell64 {
            u_plus: [-1; 8],
            u_minus: [-1; 8],
        };
        assert_eq!(cell.besov_peak_norm(0), 16);
        cell.viscous_damp(1);
        assert_eq!(cell, ChiralDyadicCell64::ZERO);
        assert_eq!(cell.besov_peak_norm(0), 0);
    }

    #[test]
    fn step_preserves_l2_and_contracts_besov_surge() {
        let mut cell = ChiralDyadicCell64 {
            u_plus: [
                120_000, -80_000, 50_000, -30_000, 20_000, -10_000, 5_000, -1,
            ],
            u_minus: [
                -90_000, 70_000, -60_000, 40_000, -25_000, 15_000, -8_000, -1,
            ],
        };
        let mut prev_l2 = cell.l2_energy_u128();
        let initial_besov = cell.besov_peak_norm(0);

        for _ in 0..16 {
            cell.step(32, 100_000, 2048);
            let cur_l2 = cell.l2_energy_u128();
            assert!(
                cur_l2 <= prev_l2,
                "L2 energy increased: {cur_l2} > {prev_l2}"
            );
            prev_l2 = cur_l2;
        }
        assert!(
            cell.besov_peak_norm(0) < initial_besov,
            "Besov norm must contract under surge viscosity"
        );
        // s_shift clamping never panics
        let _ = cell.besov_peak_norm(99);
    }

    #[test]
    fn horizon_injection_and_chirality_separation() {
        let mut cell = ChiralDyadicCell64::ZERO;
        assert_eq!(cell.chirality_index_q16(), 0);
        assert_eq!(ChiralDyadicCell64::shell_for_dt_ns(10_000), 7);
        assert_eq!(ChiralDyadicCell64::shell_for_dt_ns(100_000), 5);
        assert_eq!(ChiralDyadicCell64::shell_for_dt_ns(1_000_000), 4);
        assert_eq!(ChiralDyadicCell64::shell_for_dt_ns(200_000_000), 0);

        // Quote-stuffing cancellations across 10 us, 100 us, 1 ms -> heterochiral
        cell.inject_horizon_delta(10_000, 40_000, false);
        cell.inject_horizon_delta(100_000, 30_000, false);
        cell.inject_horizon_delta(1_000_000, 20_000, false);
        assert_eq!(cell.homochiral_norm(), 0);
        assert_eq!(cell.heterochiral_norm(), 90_000);
        assert_eq!(cell.chirality_index_q16(), -65_536);

        // Causal execution burst -> purely homochiral cell
        let mut causal = ChiralDyadicCell64::ZERO;
        causal.inject_horizon_delta(1_000_000, 50_000, true);
        assert_eq!(causal.chirality_index_q16(), 65_536);
    }

    #[test]
    fn helical_phase_t2_and_arena_operations() {
        let mut phase = HelicalPhaseT2::ZERO;
        assert_eq!(phase.pitch_q12(), 0);
        phase.advance(16_384, 0);
        assert_eq!(phase.pitch_q12(), 2048);
        phase.advance(16_384, 0);
        assert_eq!(phase.pitch_q12(), 4096);
        phase.advance(16_384, 0);
        assert_eq!(phase.pitch_q12(), 2048);
        phase.advance(16_384, 0);
        assert_eq!(phase.pitch_q12(), 0);

        phase.advance_winding(100, 3, 5);
        assert_eq!(phase.theta_tor, 300);
        assert_eq!(phase.theta_pol, 500);

        let mut arena = ChiralDyadicArena64::<4>::new();
        assert!(arena.is_64b_aligned());
        arena
            .cell_mut(1)
            .unwrap()
            .inject_horizon_delta(10_000, 65_536, false);
        arena
            .cell_mut(2)
            .unwrap()
            .inject_horizon_delta(500_000, 65_536, true);
        let e0 = arena.total_l2_energy_u128();
        arena.step_all(64, 50_000, phase.pitch_q12());
        assert_eq!(arena.step_counter(), 1);
        assert!(arena.total_l2_energy_u128() <= e0);
        assert!(arena.max_besov_peak_norm(0) > 0);
        arena.reset();
        assert_eq!(arena.step_counter(), 0);
        assert_eq!(arena.total_l2_energy_u128(), 0);
    }
}
