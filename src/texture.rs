//! Textures in the layouts the texture units read: micro-tiles of 64 bytes in
//! T-format (4 KiB tiles) or LT-format (raster order) for small levels, the
//! levels from small to large with level 0 last. VideoCoreIV-AG100-R, sections
//! 4 and 11.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    Rgba8888,
    Rgb565,
    /// One byte per texel; reads as (l, l, l, 1).
    Luminance,
    /// Two bytes per texel; reads as (l, l, l, a).
    LuminanceAlpha,
    /// 64-bit blocks of 4x4 texels.
    Etc1,
    /// Plain rows a power of two apart, without smaller levels.
    Raster8888,
}
impl Format {
    pub fn code(self) -> u32 {
        match self {
            Format::Rgba8888 => 0,
            Format::Rgb565 => 4,
            Format::Luminance => 5,
            Format::LuminanceAlpha => 7,
            Format::Etc1 => 8,
            Format::Raster8888 => 16,
        }
    }
    pub fn from_code(code: u32) -> Option<Self> {
        [Format::Rgba8888, Format::Rgb565, Format::Luminance, Format::LuminanceAlpha, Format::Etc1, Format::Raster8888].into_iter().find(|f| f.code() == code)
    }
    /// Bytes of one element (a texel, or an ETC1 block) and the elements of a micro-tile.
    fn element(self) -> (usize, [usize; 2]) {
        match self {
            Format::Rgba8888 | Format::Raster8888 => (4, [4, 4]),
            Format::Rgb565 | Format::LuminanceAlpha => (2, [8, 4]),
            Format::Luminance => (1, [8, 8]),
            Format::Etc1 => (8, [2, 4]),
        }
    }
    fn elements(self, texels: usize) -> usize {
        if self == Format::Etc1 { texels.div_ceil(4) } else { texels }
    }
}

/// Byte offset of micro-tile (x, y) in a T-format image `stride` micro-tiles wide.
fn t_format(x: usize, y: usize, stride: usize) -> usize {
    let (tiles, tx, ty) = (stride / 8, x / 8, y / 8);
    let odd = ty % 2 == 1;
    let tx = if odd { tiles - 1 - tx } else { tx };
    let sub = (y / 4 % 2) * 2 + x / 4 % 2;
    let sub = if odd { [2, 1, 3, 0] } else { [0, 3, 1, 2] }[sub];
    4096 * (ty * tiles + tx) + 1024 * sub + 64 * (y % 4 * 4 + x % 4)
}

/// Micro-tiles across and down a level, and whether they are in raster order:
/// so they are with up to four of them either way.
fn micro_tiles(format: Format, size: [usize; 2]) -> ([usize; 2], bool) {
    let (_, unit) = format.element();
    let n = [0, 1].map(|k| format.elements(size[k]).div_ceil(unit[k]));
    if n[0] <= 4 || n[1] <= 4 { (n, true) } else { (n.map(|n| n.next_multiple_of(8)), false) }
}
/// Bytes of one level.
pub fn bytes(format: Format, size: [usize; 2]) -> usize {
    if format == Format::Raster8888 {
        return size[0].next_power_of_two() * size[1] * 4;
    }
    let ([w, h], _) = micro_tiles(format, size);
    w * h * 64
}
/// Where element (x, y) of a level is.
pub fn place(format: Format, size: [usize; 2], x: usize, y: usize) -> usize {
    let (bytes, [uw, uh]) = format.element();
    if format == Format::Raster8888 {
        return (y * size[0].next_power_of_two() + x) * bytes;
    }
    let ([across, _], raster) = micro_tiles(format, size);
    let (ux, uy) = (x / uw, y / uh);
    (if raster { (uy * across + ux) * 64 } else { t_format(ux, uy, across) }) + (y % uh * uw + x % uw) * bytes
}
/// One level's elements, row by row, in the hardware's layout.
fn tile(format: Format, size: [usize; 2], data: &[u8]) -> Vec<u8> {
    let (one, [w, h]) = (format.element().0, size.map(|n| format.elements(n)));
    assert_eq!(data.len(), w * h * one);
    let mut out = vec![0; bytes(format, size)];
    for (n, element) in data.chunks_exact(one).enumerate() {
        let at = place(format, size, n % w, n / w);
        out[at..at + one].copy_from_slice(element);
    }
    out
}
/// The way back.
pub fn untile(format: Format, size: [usize; 2], tiled: &[u8]) -> Vec<u8> {
    let (one, [w, h]) = (format.element().0, size.map(|n| format.elements(n)));
    (0..w * h)
        .flat_map(|n| {
            let at = place(format, size, n % w, n / w);
            &tiled[at..at + one]
        })
        .copied()
        .collect()
}

pub struct Texture {
    pub format: Format,
    pub size: [u32; 2],
    pub levels: u32,
    /// Bytes before level 0.
    pub base: usize,
    pub data: Vec<u8>,
}

impl Texture {
    /// `levels[n]` is the image at half the size of `levels[n - 1]`.
    pub fn new(format: Format, size: [u32; 2], levels: &[Vec<u8>]) -> Self {
        assert!(size.iter().all(|n| n.is_power_of_two() || levels.len() == 1));
        let mut data = Vec::new();
        let mut base = 0;
        for (n, level) in levels.iter().enumerate().rev() {
            let level = tile(format, size.map(|s| (s as usize >> n).max(1)), level);
            if n == 0 {
                // Level 0 starts on a 4 KiB boundary and the others end there.
                let pad = data.len().next_multiple_of(4096) - data.len();
                data.splice(0..0, std::iter::repeat_n(0, pad));
                base = data.len();
            }
            data.extend(level);
        }
        Self { format, size, levels: levels.len() as u32, base, data }
    }
    /// The unit's configuration words, with `bus` the address of `data`.
    pub fn config(&self, bus: u32, sampler: Sampler) -> [u32; 3] {
        config(self.format, self.size, self.levels, bus + self.base as u32, sampler)
    }
}
/// A `.tex` file: magic, format, width, height, levels, offset of level 0, then
/// the bytes as the hardware reads them.
const MAGIC: u32 = 0x4234_5854;
pub const HEAD: usize = 24;
impl Texture {
    pub fn to_file(&self) -> Vec<u8> {
        let head = [MAGIC, self.format.code(), self.size[0], self.size[1], self.levels, self.base as u32];
        head.iter().flat_map(|w| w.to_le_bytes()).chain(self.data.iter().copied()).collect()
    }
    /// The texture without its data, which is the bytes from `HEAD` on.
    pub fn head(bytes: &[u8]) -> Option<Self> {
        let head: [u32; 6] = std::array::from_fn(|n| bytes.get(n * 4..n * 4 + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap())));
        (head[0] == MAGIC).then_some(())?;
        Some(Self { format: Format::from_code(head[1])?, size: [head[2], head[3]], levels: head[4], base: head[5] as usize, data: Vec::new() })
    }
    pub fn from_file(bytes: &[u8]) -> Option<Self> {
        let (head, data) = bytes.split_at_checked(24)?;
        let head: [u32; 6] = std::array::from_fn(|n| u32::from_le_bytes(head[n * 4..n * 4 + 4].try_into().unwrap()));
        (head[0] == MAGIC).then_some(())?;
        Some(Self { format: Format::from_code(head[1])?, size: [head[2], head[3]], levels: head[4], base: head[5] as usize, data: data.to_vec() })
    }
    /// From the raw levels a cook writes: width, height, count, rgba8888.
    pub fn from_raw(format: Format, raw: &[u8]) -> Self {
        let word = |n: usize| u32::from_le_bytes(raw[n * 4..n * 4 + 4].try_into().unwrap());
        let (size, count) = ([word(0), word(1)], (word(2) & !PLAIN) as usize);
        let mut at = 12;
        let levels: Vec<Vec<u8>> = (0..count)
            .map(|n| {
                let [w, h] = size.map(|s| s as usize >> n);
                let rgba = &raw[at..at + w * h * 4];
                at += w * h * 4;
                encode(format, [w, h], rgba)
            })
            .collect();
        Self::new(format, size, &levels)
    }
}
/// With the count of levels in a raw file whose picture must not be compressed (console/still/app/dress.py in ThreeRT).
const PLAIN: u32 = 1 << 16;
pub fn plain(raw: &[u8]) -> bool {
    raw.get(8..12).is_some_and(|n| u32::from_le_bytes(n.try_into().unwrap()) & PLAIN != 0)
}

/// One level of rgba8888 in `format`'s elements.
pub fn encode(format: Format, size: [usize; 2], rgba: &[u8]) -> Vec<u8> {
    let texels = || rgba.chunks_exact(4).enumerate();
    match format {
        Format::Rgba8888 | Format::Raster8888 => rgba.to_vec(),
        Format::Luminance => texels().map(|(_, p)| p[0]).collect(),
        Format::LuminanceAlpha => texels().flat_map(|(_, p)| [p[0], p[1]]).collect(),
        Format::Rgb565 => texels()
            .flat_map(|(n, p)| {
                // Ordered dither, so slopes do not step.
                const BAYER: [f32; 16] = [0., 8., 2., 10., 12., 4., 14., 6., 3., 11., 1., 9., 15., 7., 13., 5.];
                let d = (BAYER[n / size[0] % 4 * 4 + n % size[0] % 4] + 0.5) / 16.0;
                let q = |v: u8, max: f32| (v as f32 / 255.0 * max + d).floor().min(max) as u16;
                (q(p[0], 31.0) << 11 | q(p[1], 63.0) << 5 | q(p[2], 31.0)).to_le_bytes()
            })
            .collect(),
        Format::Etc1 => crate::etc1::level(size, rgba),
    }
}

#[derive(Clone, Copy)]
pub struct Sampler {
    /// 0 repeat, 1 clamp, 2 mirror.
    pub wrap: [u32; 2],
    pub nearest: bool,
    /// Nearest level instead of a blend of two.
    pub bilinear: bool,
}
impl Default for Sampler {
    fn default() -> Self {
        Self { wrap: [0; 2], nearest: false, bilinear: false }
    }
}
/// Bit of a texture's second word: a block's four rows come top first. Without
/// it V3D reads them from the bottom up, for pictures with that origin.
pub const ETC_FLIP: u32 = 1 << 19;
pub fn config(format: Format, size: [u32; 2], levels: u32, level0: u32, s: Sampler) -> [u32; 3] {
    assert_eq!(level0 % 4096, 0);
    let min = match (levels > 1, s.nearest, s.bilinear) {
        (false, nearest, _) => nearest as u32,
        (true, true, _) => 2,
        // Bilinear of the nearest level (4), or of two (5).
        (true, false, bilinear) => if bilinear { 4 } else { 5 },
    };
    let code = format.code();
    let flip = if format == Format::Etc1 { ETC_FLIP } else { 0 };
    [
        level0 | (code & 15) << 4 | (levels - 1),
        (code >> 4) << 31 | (size[1] & 2047) << 20 | (size[0] & 2047) << 8 | flip | (s.nearest as u32) << 7 | min << 4 | s.wrap[1] << 2 | s.wrap[0],
        0,
    ]
}

/// Half-size levels by averaging, down to one texel.
pub fn mipmaps(size: [u32; 2], rgba: &[u8]) -> Vec<Vec<u8>> {
    let mut levels = vec![rgba.to_vec()];
    let [mut w, mut h] = size.map(|n| n as usize);
    while w > 1 || h > 1 {
        let last = levels.last().unwrap();
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = Vec::with_capacity(nw * nh * 4);
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let at = |x: usize, y: usize| last[((y.min(h - 1)) * w + x.min(w - 1)) * 4 + c] as u32;
                    next.push(((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        [w, h] = [nw, nh];
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_format_places_every_micro_tile_once() {
        let stride = 24;
        let mut seen: Vec<usize> = (0..16).flat_map(|y| (0..stride).map(move |x| t_format(x, y, stride))).collect();
        seen.sort();
        assert!(seen.iter().enumerate().all(|(n, &at)| at == n * 64));
    }
    #[test]
    fn level_zero_is_page_aligned_and_last() {
        let size = [256, 128];
        let texture = Texture::new(Format::Rgba8888, size, &mipmaps(size, &vec![7; 256 * 128 * 4]));
        assert_eq!((texture.levels, texture.base % 4096, texture.data.len() - texture.base), (9, 0, 256 * 128 * 4));
    }
}
