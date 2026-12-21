//! Packed 2-bit ternary (`t2`) linear layers and FP16 conversion utilities.
//!
//! Encoding per 2-bit lane:
//! - `0b00` => `0`
//! - `0b01` => `+1`
//! - `0b10` => `-1`
//! - `0b11` => `0` (reserved)
//!
//! Four weights pack into one byte (LSB-first). Each group of 128 weights shares
//! one IEEE-754 binary16 (`u16`) scale factor.

pub const T2_GROUP_SIZE: usize = 128;

/// Convert `f32` to IEEE-754 binary16 (`u16`).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Convert IEEE-754 binary16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// A 2-bit ternary packed linear weight matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct T2Linear {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Packed ternary weights: `(out_dim * in_dim) / 4` bytes.
    pub data: Vec<u8>,
    /// FP16 scale per 128-weight group: `(out_dim * in_dim) / 128` elements.
    pub scales: Vec<u16>,
}

impl T2Linear {
    /// Allocate a deterministically initialized `t2` weight matrix directly in packed form
    /// (never materializing an FP32 matrix) so peak RSS stays minimal.
    pub fn new_deterministic(out_dim: usize, in_dim: usize, seed: u64) -> Self {
        assert_eq!((out_dim * in_dim) % T2_GROUP_SIZE, 0);
        let n_weights = out_dim * in_dim;
        let n_bytes = n_weights / 4;
        let n_groups = n_weights / T2_GROUP_SIZE;

        let mut data = vec![0u8; n_bytes];
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        // Fill 8 bytes at a time using xorshift64*, masking out 0b11 to 0b00.
        let mut i = 0;
        while i + 8 <= n_bytes {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
            // Convert any 0b11 pair into 0b00 so distribution is ~50% zero, 25% +1, 25% -1.
            let mask11 = r & (r >> 1) & 0x5555_5555_5555_5555;
            let clean = r & !(mask11 | (mask11 << 1));
            data[i..i + 8].copy_from_slice(&clean.to_le_bytes());
            i += 8;
        }
        while i < n_bytes {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let b = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) & 0xff) as u8;
            let mask11 = b & (b >> 1) & 0x55;
            data[i] = b & !(mask11 | (mask11 << 1));
            i += 1;
        }

        let scale = f32_to_f16(1.0 / (in_dim as f32).sqrt());
        let scales = vec![scale; n_groups];

        Self {
            out_dim,
            in_dim,
            data,
            scales,
        }
    }

    pub fn param_count(&self) -> usize {
        self.out_dim * self.in_dim
    }

    pub fn packed_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 2
    }

    /// Compute `out = W * x` where `x.len() == in_dim` and `out.len() == out_dim`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);

        let groups_per_row = self.in_dim / T2_GROUP_SIZE;
        let bytes_per_group = T2_GROUP_SIZE / 4; // 32 bytes

        for (r, out_val) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            let row_group_base = r * groups_per_row;
            for g in 0..groups_per_row {
                let scale = f16_to_f32(self.scales[row_group_base + g]);
                let byte_base = (row_group_base + g) * bytes_per_group;
                let x_base = g * T2_GROUP_SIZE;
                let mut g_acc = 0.0f32;
                for b_idx in 0..bytes_per_group {
                    let packed = self.data[byte_base + b_idx];
                    let x_off = x_base + b_idx * 4;
                    let c0 = packed & 0x03;
                    let c1 = (packed >> 2) & 0x03;
                    let c2 = (packed >> 4) & 0x03;
                    let c3 = (packed >> 6) & 0x03;
                    if c0 == 1 {
                        g_acc += x[x_off];
                    } else if c0 == 2 {
                        g_acc -= x[x_off];
                    }
                    if c1 == 1 {
                        g_acc += x[x_off + 1];
                    } else if c1 == 2 {
                        g_acc -= x[x_off + 1];
                    }
                    if c2 == 1 {
                        g_acc += x[x_off + 2];
                    } else if c2 == 2 {
                        g_acc -= x[x_off + 2];
                    }
                    if c3 == 1 {
                        g_acc += x[x_off + 3];
                    } else if c3 == 2 {
                        g_acc -= x[x_off + 3];
                    }
                }
                acc += g_acc * scale;
            }
            *out_val = acc;
        }
    }
}
