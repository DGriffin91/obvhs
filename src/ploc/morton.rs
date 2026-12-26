// http://www.graphics.stanford.edu/~seander/bithacks.html#InterleaveBMN
// TODO evaluate Extended Morton Codes for High Performance Bounding Volume Hierarchy Construction:
// https://www.dcgi.fel.cvut.cz/projects/emc/emc2017.pdf
// https://www.highperformancegraphics.org/wp-content/uploads/2017/Papers-Session3/HPG207_ExtendedMortonCodes.pdf

//---------------------------------------------------
// --- 10 bit resolution per channel morton curve ---
//---------------------------------------------------

use glam::DVec3;

#[cfg(target_arch = "x86_64")]
const MORTON64_MASK_X: u64 = 0x1249_2492_4924_9249;
#[cfg(target_arch = "x86_64")]
const MORTON64_MASK_Y: u64 = 0x2492_4924_9249_2492;
#[cfg(target_arch = "x86_64")]
const MORTON64_MASK_Z: u64 = 0x4924_9249_2492_4924;

#[inline]
pub fn split_by_3_u32(a: u16) -> u32 {
    let mut x = a as u32 & 0x3ff; // we only look at the first 10 bits
    x = (x | x << 16) & 0x30000ff;
    x = (x | x << 8) & 0x300f00f;
    x = (x | x << 4) & 0x30c30c3;
    x = (x | x << 2) & 0x9249249;
    x
}

#[inline]
/// Encode x,y,z position into a u64 morton value.
/// Input should be 0..=2u16.pow(10) (or 1u16 << 10)
/// (only included for reference, this isn't reasonably accurate for most BVHs)
pub fn morton_encode_u32(x: u16, y: u16, z: u16) -> u32 {
    split_by_3_u32(x) | split_by_3_u32(y) << 1 | split_by_3_u32(z) << 2
}

//---------------------------------------------------
// --- 21 bit resolution per channel morton curve ---
//---------------------------------------------------

#[inline]
#[cfg(any(not(all(target_arch = "x86_64", target_feature = "bmi2")), test))]
fn split_by_3_u64_scalar(a: u32) -> u64 {
    let mut x = a as u64 & 0x1fffff; // we only look at the first 21 bits
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    x = (x | x << 2) & 0x1249249249249249;
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) unsafe fn morton_encode_u64_bmi2(x: u32, y: u32, z: u32) -> u64 {
    core::arch::x86_64::_pdep_u64(x as u64, MORTON64_MASK_X)
        | core::arch::x86_64::_pdep_u64(y as u64, MORTON64_MASK_Y)
        | core::arch::x86_64::_pdep_u64(z as u64, MORTON64_MASK_Z)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) unsafe fn morton_encode_u64_unorm_bmi2(p: DVec3) -> u64 {
    let p = p * (1 << 21) as f64;
    unsafe { morton_encode_u64_bmi2(p.x as u32, p.y as u32, p.z as u32) }
}

#[inline]
pub fn split_by_3_u64(a: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 is enabled at compile time via target_feature.
        unsafe { core::arch::x86_64::_pdep_u64(a as u64, MORTON64_MASK_X) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        split_by_3_u64_scalar(a)
    }
}

#[inline]
/// Encode x,y,z position into a u64 morton value.
/// Input should be 0..=2u32.pow(21) (or 1u32 << 21)
pub fn morton_encode_u64(x: u32, y: u32, z: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 is enabled at compile time via target_feature.
        unsafe { morton_encode_u64_bmi2(x, y, z) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        split_by_3_u64(x) | split_by_3_u64(y) << 1 | split_by_3_u64(z) << 2
    }
}

#[inline]
/// Encode a DVec3 position into a u64 morton value.
/// Input should be 0.0..=1.0
pub fn morton_encode_u64_unorm(p: DVec3) -> u64 {
    let p = p * (1 << 21) as f64;
    morton_encode_u64(p.x as u32, p.y as u32, p.z as u32)
}

//---------------------------------------------------
// --- 42 bit resolution per channel morton curve ---
//---------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) unsafe fn morton_encode_u128_bmi2(x: u64, y: u64, z: u64) -> u128 {
    let lo = unsafe { morton_encode_u64_bmi2(x as u32, y as u32, z as u32) } as u128;
    let hi = unsafe {
        morton_encode_u64_bmi2((x >> 21) as u32, (y >> 21) as u32, (z >> 21) as u32)
    } as u128;
    lo | (hi << 63)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) unsafe fn morton_encode_u128_unorm_bmi2(p: DVec3) -> u128 {
    let p = p * (1u64 << 42) as f64;
    unsafe { morton_encode_u128_bmi2(p.x as u64, p.y as u64, p.z as u64) }
}

#[inline]
pub fn split_by_3_u128(a: u64) -> u128 {
    let lo = split_by_3_u64(a as u32) as u128;
    let hi = split_by_3_u64((a >> 21) as u32) as u128;
    lo | (hi << 63)
}

#[inline]
/// Encode x,y,z position into a u128 morton value.
/// Input should be 0..=2u64.pow(42) (or 1u64 << 42)
pub fn morton_encode_u128(x: u64, y: u64, z: u64) -> u128 {
    let lo = morton_encode_u64(x as u32, y as u32, z as u32) as u128;
    let hi = morton_encode_u64((x >> 21) as u32, (y >> 21) as u32, (z >> 21) as u32) as u128;
    lo | (hi << 63)
}

#[inline]
/// Encode a DVec3 position into a u128 morton value.
/// Input should be 0.0..=1.0
pub fn morton_encode_u128_unorm(p: DVec3) -> u128 {
    let p = p * (1u64 << 42) as f64;
    morton_encode_u128(p.x as u64, p.y as u64, p.z as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn split_by_3_u128_reference(a: u64) -> u128 {
        let mut x = a as u128 & 0x3ffffffffff;
        x = (x | x << 64) & 0x3ff0000000000000000ffffffff;
        x = (x | x << 32) & 0x3ff00000000ffff00000000ffff;
        x = (x | x << 16) & 0x30000ff0000ff0000ff0000ff0000ff;
        x = (x | x << 8) & 0x300f00f00f00f00f00f00f00f00f00f;
        x = (x | x << 4) & 0x30c30c30c30c30c30c30c30c30c30c3;
        x = (x | x << 2) & 0x9249249249249249249249249249249;
        x
    }

    #[test]
    fn test_morton_u64_bit_exact() {
        let edges = [
            0u32,
            1,
            2,
            0x1f_ffff,
            0x20_0000,
            0x0015_5555,
            0x000a_aaaa,
            u32::MAX,
        ];
        for &a in &edges {
            assert_eq!(split_by_3_u64(a), split_by_3_u64_scalar(a));
        }

        let mut s = 0xfeed_face_cafe_babe_u64;
        let has_bmi2 = {
            #[cfg(target_arch = "x86_64")]
            {
                std::is_x86_feature_detected!("bmi2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };

        for _ in 0..50_000 {
            let x = next_u64(&mut s) as u32;
            let y = next_u64(&mut s) as u32;
            let z = next_u64(&mut s) as u32;
            let expected = split_by_3_u64_scalar(x)
                | (split_by_3_u64_scalar(y) << 1)
                | (split_by_3_u64_scalar(z) << 2);
            assert_eq!(morton_encode_u64(x, y, z), expected);
            #[cfg(target_arch = "x86_64")]
            if has_bmi2 {
                assert_eq!(unsafe { morton_encode_u64_bmi2(x, y, z) }, expected);
            }
        }
    }

    #[test]
    fn test_morton_u128_bit_exact() {
        let edges = [
            0u64,
            1,
            (1u64 << 21) - 1,
            1u64 << 21,
            (1u64 << 42) - 1,
            1u64 << 42,
            0x0000_02aa_aaaa_aaaa,
            0x0000_0155_5555_5555,
            u64::MAX,
        ];
        for &a in &edges {
            assert_eq!(split_by_3_u128(a), split_by_3_u128_reference(a));
        }

        let mut s = 0xdead_beef_1337_4242_u64;
        let has_bmi2 = {
            #[cfg(target_arch = "x86_64")]
            {
                std::is_x86_feature_detected!("bmi2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };

        for _ in 0..50_000 {
            let x = next_u64(&mut s);
            let y = next_u64(&mut s);
            let z = next_u64(&mut s);
            let expected = split_by_3_u128_reference(x)
                | (split_by_3_u128_reference(y) << 1)
                | (split_by_3_u128_reference(z) << 2);
            assert_eq!(morton_encode_u128(x, y, z), expected);
            #[cfg(target_arch = "x86_64")]
            if has_bmi2 {
                assert_eq!(unsafe { morton_encode_u128_bmi2(x, y, z) }, expected);
            }
        }
    }
}
