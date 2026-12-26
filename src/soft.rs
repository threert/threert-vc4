//! The V3D block in software, for computers that have none: it reads the same
//! control lists, runs the same QPU programs 16 lanes at a time and writes the
//! picture into the same memory. It checks no timing rules; `compiler/src/sim.ts`
//! does that for every program.
use crate::{
    cl,
    etc1,
    gpu::List,
    mem::Mapping,
    texture::{self, Format},
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

const LANES: usize = 16;
type V = [u32; LANES];
fn f(v: u32) -> f32 {
    f32::from_bits(v)
}

struct Inst {
    sig: u32,
    ldi: Option<u32>,
    /// Small immediate in place of file B.
    imm: Option<u32>,
    unpack: u32,
    pm: bool,
    pack: u32,
    sf: bool,
    ws: bool,
    cond: [u32; 2],
    dst: [usize; 2],
    op: [u32; 2],
    from: [usize; 2],
    /// Inputs: a and b of the ADD unit, then of the MUL unit.
    mux: [usize; 4],
}
const THREAD_END: u32 = 3;
const LOAD_COLOUR: u32 = 8;
const LOAD_COLOUR_END: u32 = 9;
const SWITCH: u32 = 2;
const LAST_SWITCH: u32 = 6;
const LOAD_TEXEL: u32 = 10;

fn decode(low: u32, high: u32) -> Inst {
    let sig = high >> 28;
    let code = low >> 12 & 63;
    let imm = (sig == 13).then(|| match code {
        0..=15 => code,
        16..=31 => (code as i32 - 32) as u32,
        32..=39 => 2f32.powi(code as i32 - 32).to_bits(),
        _ => 2f32.powi(code as i32 - 48).to_bits(),
    });
    let ldi = sig == 14;
    Inst {
        sig,
        ldi: ldi.then_some(low),
        imm,
        unpack: if ldi { 0 } else { high >> 25 & 7 },
        pm: high >> 24 & 1 == 1,
        pack: high >> 20 & 15,
        cond: [high >> 17 & 7, high >> 14 & 7],
        sf: high >> 13 & 1 == 1,
        ws: high >> 12 & 1 == 1,
        dst: [(high >> 6 & 63) as usize, (high & 63) as usize],
        op: if ldi { [0; 2] } else { [low >> 24 & 31, low >> 29] },
        from: [(low >> 18 & 63) as usize, code as usize],
        mux: if ldi { [0; 4] } else { [low >> 9 & 7, low >> 6 & 7, low >> 3 & 7, low & 7].map(|m| m as usize) },
    }
}
/// A program up to its end and the two instructions after it.
fn program(memory: &[u8]) -> Vec<Inst> {
    let mut code = Vec::new();
    let mut left = usize::MAX;
    for pair in memory.chunks_exact(8) {
        let word = |n: usize| u32::from_le_bytes(pair[n..n + 4].try_into().unwrap());
        let inst = decode(word(0), word(4));
        if inst.sig == THREAD_END || inst.sig == LOAD_COLOUR_END {
            left = 3;
        }
        code.push(inst);
        left -= 1;
        if left == 0 {
            break;
        }
    }
    code
}

fn half(h: u32) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    sign * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}
fn to_half(v: f32) -> u32 {
    let (sign, a) = (if v.is_sign_negative() { 0x8000 } else { 0 }, v.abs());
    if a >= 65504.0 {
        return sign | 0x7bff;
    }
    if a < 2f32.powi(-14) {
        return sign | (a * 2f32.powi(24)).round() as u32;
    }
    let e = ((a.to_bits() >> 23) as i32) - 127;
    sign | (((e + 15) as u32) << 10) + ((a * 2f32.powi(-e) - 1.0) * 1024.0).round() as u32
}
fn bytes(a: u32, b: u32, f: impl Fn(u32, u32) -> u32) -> u32 {
    [0, 8, 16, 24].into_iter().fold(0, |w, s| w | (f(a >> s & 255, b >> s & 255) & 255) << s)
}
fn each(a: &V, b: &V, f: impl Fn(u32, u32) -> u32) -> V {
    std::array::from_fn(|l| f(a[l], b[l]))
}
fn floats(a: &V, b: &V, g: impl Fn(f32, f32) -> f32) -> V {
    std::array::from_fn(|l| g(f(a[l]), f(b[l])).to_bits())
}
fn flush(v: f32) -> f32 {
    if v.abs() < f32::MIN_POSITIVE { 0.0 } else { v }
}
fn add(op: u32, a: &V, b: &V) -> V {
    match op {
        1 => floats(a, b, |a, b| flush(a + b)),
        2 => floats(a, b, |a, b| flush(a - b)),
        3 => floats(a, b, f32::min),
        4 => floats(a, b, f32::max),
        5 => floats(a, b, |a, b| a.abs().min(b.abs())),
        6 => floats(a, b, |a, b| a.abs().max(b.abs())),
        7 => each(a, b, |a, _| f(a) as i32 as u32),
        8 => each(a, b, |a, _| (a as i32 as f32).to_bits()),
        12 => each(a, b, |a, b| a.wrapping_add(b)),
        13 => each(a, b, |a, b| a.wrapping_sub(b)),
        14 => each(a, b, |a, b| a >> (b & 31)),
        15 => each(a, b, |a, b| (a as i32 >> (b & 31)) as u32),
        16 => each(a, b, |a, b| a.rotate_right(b & 31)),
        17 => each(a, b, |a, b| a << (b & 31)),
        18 => each(a, b, |a, b| (a as i32).min(b as i32) as u32),
        19 => each(a, b, |a, b| (a as i32).max(b as i32) as u32),
        20 => each(a, b, |a, b| a & b),
        21 => each(a, b, |a, b| a | b),
        22 => each(a, b, |a, b| a ^ b),
        23 => each(a, b, |a, _| !a),
        24 => each(a, b, |a, _| a.leading_zeros()),
        30 => each(a, b, |a, b| bytes(a, b, |x, y| (x + y).min(255))),
        31 => each(a, b, |a, b| bytes(a, b, |x, y| x.saturating_sub(y))),
        other => panic!("ADD operation {other}"),
    }
}
fn mul(op: u32, a: &V, b: &V) -> V {
    match op {
        1 => floats(a, b, |a, b| flush(a * b)),
        2 => each(a, b, |a, b| (a & 0xff_ffff).wrapping_mul(b & 0xff_ffff)),
        3 => each(a, b, |a, b| bytes(a, b, |x, y| (x * y + 127) / 255)),
        4 => each(a, b, |a, b| bytes(a, b, u32::min)),
        5 => each(a, b, |a, b| bytes(a, b, u32::max)),
        6 => each(a, b, |a, b| bytes(a, b, |x, y| (x + y).min(255))),
        _ => each(a, b, |a, b| bytes(a, b, |x, y| x.saturating_sub(y))),
    }
}
fn pack_a(old: u32, value: u32, pack: u32, float: bool) -> u32 {
    let shift = |n: u32| n * 8;
    match pack {
        0 | 8 => value,
        1 | 2 | 9 | 10 => {
            let h = if float { to_half(f(value)) } else if pack >= 9 { (value as i32).clamp(-32768, 32767) as u32 & 0xffff } else { value & 0xffff };
            if pack == 1 || pack == 9 { old & 0xffff_0000 | h } else { old & 0xffff | h << 16 }
        }
        3 => (value & 255) * 0x0101_0101,
        11 => (value as i32).clamp(0, 255) as u32 * 0x0101_0101,
        4..=7 => old & !(255 << shift(pack - 4)) | (value & 255) << shift(pack - 4),
        _ => old & !(255 << shift(pack - 12)) | ((value as i32).clamp(0, 255) as u32) << shift(pack - 12),
    }
}

/// What a program reads and writes beyond its registers.
trait Around {
    fn vary(&mut self) -> V;
    fn vpm(&mut self) -> V;
    fn put(&mut self, _row: V) {}
    fn depth(&mut self, _z: &V, _mask: u16) {}
    fn colour(&mut self, _c: &V, _mask: u16, _sample: Option<usize>) {}
    fn tile(&mut self, _sample: usize) -> V {
        [0; LANES]
    }
    fn texel(&mut self, _config: &[u32], _s: &V, _t: &V, _b: Option<&V>) -> V {
        [0; LANES]
    }
    /// Pixels across or down.
    fn pixel(&self, _axis: usize) -> V {
        [0; LANES]
    }
    /// One where the triangle shows its reverse side.
    fn reversed(&self) -> V {
        [0; LANES]
    }
}
/// Texture requests wait in a FIFO of eight slots, one for each s, t and b, and
/// their texels in one of four. Two threads share both. The V3D block stops for
/// good when a program asks for more, and takes the firmware with it.
fn fits(code: &[Inst]) {
    let share = if code.iter().any(|i| matches!(i.sig, SWITCH | LAST_SWITCH)) { 2 } else { 1 };
    let (mut waiting, mut open) = ([Vec::new(), Vec::new()], [0; 2]);
    for i in code {
        if let Some(unit @ (0 | 1)) = i.sig.checked_sub(LOAD_TEXEL) {
            waiting[unit as usize].remove(0);
        }
        for at in i.dst.iter().filter(|&&n| n >= 56) {
            let unit = (at - 56) >> 2;
            open[unit] += 1;
            if at & 3 == 0 {
                waiting[unit].push(std::mem::take(&mut open[unit]));
                let slots: usize = waiting[unit].iter().sum();
                assert!(slots * share <= 8 && waiting[unit].len() * share <= 4, "{} texture requests with {slots} slots wait in one FIFO", waiting[unit].len());
            }
        }
    }
}
fn run(code: &[Inst], uniforms: &[u8], w: V, z: V, around: &mut impl Around) {
    let mut files = [[[0u32; LANES]; 32]; 2];
    let mut acc = [[0u32; LANES]; 6];
    let (mut fz, mut fn_, mut fc) = (0u16, 0u16, 0u16);
    files[0][15] = w;
    files[1][15] = z;
    let mut at = 0;
    let mut uniform = || {
        at += 4;
        u32::from_le_bytes(uniforms[at - 4..at].try_into().unwrap())
    };
    let mut sfu: Option<(usize, V)> = None;
    struct Unit {
        config: Vec<u32>,
        t: Option<V>,
        b: Option<V>,
        fifo: std::collections::VecDeque<V>,
    }
    let mut units = [0; 2].map(|_| Unit { config: Vec::new(), t: None, b: None, fifo: Default::default() });
    let (mut reads, mut writes, mut discarded) = (0, 0, 0u16);
    for (pc, i) in code.iter().enumerate() {
        if let Some((ready, value)) = sfu {
            if ready == pc {
                acc[4] = value;
                sfu = None;
            }
        }
        let used = |mux: usize| i.op[0] != 0 && (i.mux[0] == mux || i.mux[1] == mux) || i.op[1] != 0 && (i.mux[2] == mux || i.mux[3] == mux);
        let mut fetched: Option<V> = None;
        let mut regs = [[0u32; LANES]; 2];
        let mut from = i.from;
        if i.ldi.is_some() {
            from = [39; 2];
        }
        for side in 0..2 {
            if side == 1 && i.imm.is_some() {
                regs[1] = [i.imm.unwrap(); LANES];
                continue;
            }
            regs[side] = match from[side] {
                n @ 0..=31 => if used(6 + side) { files[side][n] } else { continue },
                32 => *fetched.get_or_insert_with(|| [uniform(); LANES]),
                35 => {
                    let v = *fetched.get_or_insert_with(|| around.vary());
                    acc[5] = [0; LANES];
                    v
                }
                38 => std::array::from_fn(|l| if side == 0 { l as u32 } else { 0 }),
                41 => around.pixel(side),
                42 => if side == 0 { [15; LANES] } else { around.reversed() },
                48 => around.vpm(),
                39 => continue,
                other => panic!("read address {other}"),
            };
        }
        let float_reader = |mux: usize| {
            matches!(i.op[0], 1..=7) && (i.mux[0] == mux || i.mux[1] == mux) || i.op[1] == 1 && (i.mux[2] == mux || i.mux[3] == mux)
        };
        let unpacked = |value: &V, float: bool| -> V {
            let u = i.unpack;
            value.map(|v| match u {
                0 => v,
                1 | 2 => {
                    let h = v >> (if u == 2 { 16 } else { 0 }) & 0xffff;
                    if float { half(h).to_bits() } else { h as u16 as i16 as i32 as u32 }
                }
                3 => (v >> 24) * 0x0101_0101,
                _ => {
                    let b = v >> ((u - 4) * 8) & 255;
                    if float { (b as f32 / 255.0).to_bits() } else { b }
                }
            })
        };
        let read = |mux: usize| -> V {
            match mux {
                6 if !i.pm && i.unpack != 0 => unpacked(&regs[0], float_reader(6)),
                6 | 7 => regs[mux - 6],
                4 if i.pm && i.unpack != 0 => unpacked(&acc[4], true),
                n => acc[n],
            }
        };
        let mask = |cond: u32| match cond {
            0 => 0,
            1 => u16::MAX,
            2 => fz,
            3 => !fz,
            4 => fn_,
            5 => !fn_,
            6 => fc,
            _ => !fc,
        };
        let mut results: [Option<(V, u16)>; 2] = [None; 2];
        let mut inputs = [[0u32; LANES]; 2];
        for unit in [1, 0] {
            if i.op[unit] == 0 && i.ldi.is_none() {
                continue;
            }
            let made = match i.ldi {
                Some(value) => [value; LANES],
                None => {
                    let (a, b) = (read(i.mux[unit * 2]), read(i.mux[unit * 2 + 1]));
                    inputs = [a, b];
                    if unit == 0 { add(i.op[0], &a, &b) } else { mul(i.op[1], &a, &b) }
                }
            };
            results[unit] = Some((made, mask(i.cond[unit])));
        }
        if i.sf {
            let unit = if results[0].is_some() { 0 } else { 1 };
            let value = results[unit].unwrap().0;
            let op = if i.ldi.is_some() { 0 } else if unit == 0 { i.op[0] } else { 32 + i.op[1] };
            let bits = |test: &dyn Fn(usize) -> bool| (0..LANES).fold(0u16, |m, l| m | (test(l) as u16) << l);
            fz = bits(&|l| if matches!(op, 1..=6 | 33) { f(value[l]) == 0.0 } else { value[l] == 0 });
            fn_ = bits(&|l| value[l] >> 31 == 1);
            let [a, b] = &inputs;
            fc = match op {
                12 => bits(&|l| a[l].checked_add(b[l]).is_none()),
                13 => bits(&|l| a[l] < b[l]),
                2 => bits(&|l| f(a[l]) < f(b[l])),
                _ => 0,
            };
        }
        match i.sig {
            LOAD_TEXEL | 11 => acc[4] = units[(i.sig - LOAD_TEXEL) as usize].fifo.pop_front().expect("no texel was asked for"),
            LOAD_COLOUR | LOAD_COLOUR_END => {
                acc[4] = around.tile(reads);
                reads += 1;
            }
            _ => {}
        }
        for unit in 0..2 {
            let Some((mut value, mask)) = results[unit] else { continue };
            let is_mul = unit == 1;
            let file = (is_mul != i.ws) as usize;
            let packs = i.pm && is_mul && i.pack != 0;
            if packs {
                value = value.map(|v| (f(v) * 255.0).round().clamp(0.0, 255.0) as u32);
            }
            let put = |old: &mut V, pack: u32, float: bool| {
                for l in 0..LANES {
                    if mask >> l & 1 == 1 {
                        old[l] = if packs {
                            if pack == 3 { value[l] * 0x0101_0101 } else { old[l] & !(255 << ((pack - 4) * 8)) | value[l] << ((pack - 4) * 8) }
                        } else {
                            pack_a(old[l], value[l], pack, float)
                        };
                    }
                }
            };
            let pack = if packs { i.pack } else if !i.pm && file == 0 { i.pack } else { 0 };
            let float = if is_mul { i.op[1] == 1 } else { matches!(i.op[0], 1..=6) };
            match i.dst[unit] {
                n @ 0..=31 => put(&mut files[file][n], pack, float),
                n @ 32..=35 => put(&mut acc[n - 32], if packs { i.pack } else { 0 }, float),
                36 | 39 | 42 | 43 => {}
                49 => {}
                48 => around.put(value),
                44 => {
                    discarded = !mask;
                    around.depth(&value, mask);
                }
                n @ (45 | 46) => {
                    let whole = if packs && i.pack == 3 { value.map(|v| v * 0x0101_0101) } else { value };
                    around.colour(&whole, mask & !discarded, (n == 45).then_some(writes));
                    writes += (n == 45) as usize;
                }
                n @ 52..=55 => {
                    let g = [|v: f32| 1.0 / v, |v: f32| 1.0 / v.abs().sqrt(), |v: f32| v.exp2(), |v: f32| v.abs().log2()][n - 52];
                    sfu = Some((pc + 3, value.map(|v| g(f(v)).to_bits())));
                }
                n @ 56..=63 => {
                    let unit = &mut units[(n - 56) >> 2];
                    unit.config.push(uniform());
                    match n & 3 {
                        1 => unit.t = Some(value),
                        3 => unit.b = Some(value),
                        0 => {
                            let t = unit.t.take().expect("a texture request with t");
                            let made = around.texel(&unit.config, &value, &t, unit.b.take().as_ref());
                            unit.config.clear();
                            unit.fifo.push_back(made);
                        }
                        other => panic!("texture register {other}"),
                    }
                }
                other => panic!("write address {other}"),
            }
        }
    }
}

/// A texture's levels as rows of texels.
struct Picture {
    levels: Vec<([i32; 2], Vec<u32>)>,
}
impl Picture {
    fn read(memory: &[u8], base: u32, p0: u32, p1: u32) -> Self {
        let format = Format::from_code(p0 >> 4 & 15 | (p1 >> 31) << 4).expect("a texture format");
        let size = [p1 >> 8 & 2047, p1 >> 20 & 2047].map(|n| if n == 0 { 2048 } else { n as usize });
        let mut at = ((p0 & !0xfff) - base) as usize;
        let levels = (0..=p0 & 15)
            .map(|n| {
                let size = size.map(|s| (s >> n).max(1));
                let bytes = texture::bytes(format, size);
                if n > 0 {
                    at -= bytes;
                }
                let raw = texture::untile(format, size, &memory[at..at + bytes]);
                (size.map(|n| n as i32), texels(format, size, &raw, p1 & texture::ETC_FLIP != 0))
            })
            .collect();
        Self { levels }
    }
    fn at(&self, level: usize, wrap: u32, x: i32, y: i32) -> u32 {
        let (size, texels) = &self.levels[level];
        let place = |v: i32, n: i32, wrap: u32| match wrap {
            0 => v.rem_euclid(n),
            1 => v.clamp(0, n - 1),
            _ => { let m = v.rem_euclid(2 * n); if m < n { m } else { 2 * n - 1 - m } }
        };
        texels[(place(y, size[1], wrap >> 2 & 3) * size[0] + place(x, size[0], wrap & 3)) as usize]
    }
    fn linear(&self, level: usize, wrap: u32, s: f32, t: f32) -> [f32; 4] {
        let size = self.levels[level].0;
        let (x, y) = (s * size[0] as f32 - 0.5, t * size[1] as f32 - 0.5);
        let (i, j) = (x.floor(), y.floor());
        let (u, v) = (x - i, y - j);
        let (i, j) = (i as i32, j as i32);
        let q = [(0, 0, (1.0 - u) * (1.0 - v)), (1, 0, u * (1.0 - v)), (0, 1, (1.0 - u) * v), (1, 1, u * v)].map(|(a, b, w)| (self.at(level, wrap, i + a, j + b), w));
        std::array::from_fn(|c| q.iter().map(|(p, w)| (p >> (c * 8) & 255) as f32 * w).sum())
    }
    fn sample(&self, p1: u32, fixed: bool, s: &V, t: &V, b: Option<&V>) -> V {
        let mut out = [0; LANES];
        let size = self.levels[0].0.map(|n| n as f32);
        let filter = p1 >> 4 & 7;
        for quad in 0..LANES / 4 {
            let k = quad * 4;
            let place = |l: usize| [f(s[k + l]) * size[0], f(t[k + l]) * size[1]];
            let far = |a: usize, b: usize| { let (p, q) = (place(a), place(b)); (p[0] - q[0]).hypot(p[1] - q[1]) };
            let slope = far(1, 0).max(far(2, 0)).max(1e-6).log2();
            for l in k..k + 4 {
                let given = b.map_or(0.0, |b| f(b[l]));
                let lod = if fixed { given } else { slope + given }.clamp(0.0, (self.levels.len() - 1) as f32);
                let lod = if lod.is_nan() { 0.0 } else { lod };
                let lod = if flat() { (self.levels.len() - 1) as f32 } else { lod };
                let (s, t) = (f(s[l]), f(t[l]));
                let c = match filter {
                    // 3 blends the nearest texels of two levels: nothing here asks for it.
                    1..=3 => {
                        let level = if filter == 1 { 0 } else { lod.round() as usize };
                        let size = self.levels[level].0;
                        let p = self.at(level, p1, (s * size[0] as f32).floor() as i32, (t * size[1] as f32).floor() as i32);
                        std::array::from_fn(|c| (p >> (c * 8) & 255) as f32)
                    }
                    0 => self.linear(0, p1, s, t),
                    4 => self.linear(lod.round() as usize, p1, s, t),
                    _ => {
                        let (low, high) = (lod.floor() as usize, lod.ceil() as usize);
                        let a = self.linear(low, p1, s, t);
                        if low == high { a } else { let b = self.linear(high, p1, s, t); std::array::from_fn(|c| a[c] + (b[c] - a[c]) * lod.fract()) }
                    }
                };
                out[l] = (0..4).fold(0, |w, n| w | (c[n].round() as u32) << (n * 8));
            }
        }
        out
    }
}
/// Elements of a level, row by row, as rgba8888.
fn texels(format: Format, [w, h]: [usize; 2], raw: &[u8], flip: bool) -> Vec<u32> {
    let pair = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) as u32;
    match format {
        Format::Rgba8888 | Format::Raster8888 => raw.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(),
        Format::Luminance => raw.iter().map(|&l| l as u32 * 0x01_0101 | 0xff00_0000).collect(),
        Format::LuminanceAlpha => raw.chunks_exact(2).map(|b| b[0] as u32 * 0x01_0101 | (b[1] as u32) << 24).collect(),
        Format::Rgb565 => raw.chunks_exact(2).map(pair).map(|p| { let (r, g, b) = (p >> 11, p >> 5 & 63, p & 31); (r << 3 | r >> 2) | (g << 2 | g >> 4) << 8 | (b << 3 | b >> 2) << 16 | 0xff00_0000 }).collect(),
        Format::Etc1 => {
            let across = w.div_ceil(4);
            let mut out = vec![0; w * h];
            for (n, block) in raw.chunks_exact(8).enumerate() {
                for (k, p) in etc1::decode(block.try_into().unwrap()).iter().enumerate() {
                    let (x, y) = (n % across * 4 + k % 4, n / across * 4 + if flip { k / 4 } else { 3 - k / 4 });
                    if x < w && y < h {
                        out[y * w + x] = p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16 | 0xff00_0000;
                    }
                }
            }
            out
        }
    }
}

struct Shader {
    fs: Vec<Inst>,
    vs: Vec<Inst>,
    cs: Vec<Inst>,
    varyings: usize,
    sized: bool,
    blends: bool,
    /// Uniform streams, and attribute arrays by program: address, stride and
    /// words, in the order the VPM holds them.
    streams: [u32; 3],
    arrays: [Vec<(u32, u32, u32)>; 2],
}
struct Draw {
    shader: Arc<Shader>,
    shape: u8,
    /// Vertex numbers of the primitives, or their count when in order.
    indices: Option<u32>,
    count: u32,
    config: u32,
    line: f32,
    clip: [[i32; 2]; 2],
}
/// A vertex after both programs.
#[derive(Clone, Default)]
struct Vertex {
    clip: [f32; 4],
    at: [f32; 2],
    z: f32,
    inv: f32,
    size: f32,
    varyings: Vec<f32>,
}
impl Vertex {
    fn with(&self, own: &[f32]) -> Self {
        Self { varyings: [own, &self.varyings].concat(), ..self.clone() }
    }
}
struct Rows<'a> {
    rows: std::slice::Iter<'a, V>,
    out: Vec<V>,
}
impl Around for Rows<'_> {
    fn vary(&mut self) -> V {
        panic!("a vertex program reads a varying")
    }
    fn vpm(&mut self) -> V {
        *self.rows.next().expect("an attribute row")
    }
    fn put(&mut self, row: V) {
        self.out.push(row);
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Work {
    pub vertices: usize,
    pub triangles: usize,
    /// Primitives that reached a pixel.
    pub seen: usize,
    pub pixels: usize,
    /// Instructions of the QPUs, for vertices (both programs) and for pixels.
    pub vertex_cycles: usize,
    pub pixel_cycles: usize,
}
pub struct Soft {
    base: u32,
    pictures: Mutex<HashMap<[u32; 2], Arc<Picture>>>,
    shaders: Mutex<HashMap<u32, Arc<(Vec<Inst>, bool)>>>,
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn u8(&mut self) -> u8 {
        let v = self.0[0];
        self.0 = &self.0[1..];
        v
    }
    fn u16(&mut self) -> i32 {
        self.u8() as i32 | (self.u8() as i32) << 8
    }
    fn u32(&mut self) -> u32 {
        self.u16() as u32 | (self.u16() as u32) << 16
    }
    fn f32(&mut self) -> f32 {
        f(self.u32())
    }
}

/// A plane over the picture: value at the origin and its slopes.
type Plane = [f32; 3];
struct Triangle<'a> {
    /// a x + b y + c >= 0 inside, in sixteenths of a pixel.
    edges: [[i64; 3]; 3],
    z: Plane,
    inv: Plane,
    varyings: Vec<Plane>,
    bounds: [[i32; 2]; 2],
    draw: &'a Draw,
    reverse: bool,
    /// Where of the origin all planes are.
    origin: [f32; 2],
}
const SAMPLES: [[i32; 2]; 4] = [[6, 2], [14, 6], [2, 10], [10, 14]];

fn plane(p: [[f32; 2]; 3], v: [f32; 3], area: f32) -> Plane {
    let (d1, d2) = (v[1] - v[0], v[2] - v[0]);
    let (x1, y1, x2, y2) = (p[1][0] - p[0][0], p[1][1] - p[0][1], p[2][0] - p[0][0], p[2][1] - p[0][1]);
    [v[0], (d1 * y2 - d2 * y1) / area, (d2 * x1 - d1 * x2) / area]
}

/// One strip of the picture and the pixels waiting for their program.
struct Strip<'a> {
    soft: &'a Soft,
    memory: &'a [u8],
    width: i32,
    rows: [i32; 2],
    samples: usize,
    colour: Vec<u32>,
    depth: Vec<u32>,
    lanes: usize,
    /// Of each lane: its pixel, covered samples, and the planes' values.
    pixel: [[i32; 2]; LANES],
    reverse: V,
    cover: [u8; LANES],
    w: V,
    z: V,
    sample_z: [[u32; 4]; LANES],
    varyings: Vec<V>,
    next: usize,
    config: u32,
    work: Work,
}
impl Around for Strip<'_> {
    fn vary(&mut self) -> V {
        self.next += 1;
        self.varyings[self.next - 1]
    }
    fn vpm(&mut self) -> V {
        panic!("a fragment program reads the VPM")
    }
    fn depth(&mut self, z: &V, mask: u16) {
        for l in 0..self.lanes {
            if mask >> l & 1 == 0 {
                self.cover[l] = 0;
                continue;
            }
            let at = self.place(l);
            for s in 0..self.samples {
                if self.cover[l] >> s & 1 == 0 {
                    continue;
                }
                let z = if z[l] == self.z[l] { self.sample_z[l][s] } else { z[l] & 0xff_ffff };
                let old = self.depth[at + s];
                let pass = match self.config >> 12 & 7 {
                    0 => false,
                    1 => z < old,
                    2 => z == old,
                    3 => z <= old,
                    4 => z > old,
                    5 => z != old,
                    6 => z >= old,
                    _ => true,
                };
                if !pass {
                    self.cover[l] &= !(1 << s);
                } else if self.config >> 15 & 1 == 1 {
                    self.depth[at + s] = z;
                }
            }
        }
    }
    fn colour(&mut self, c: &V, mask: u16, sample: Option<usize>) {
        for l in 0..self.lanes {
            if mask >> l & 1 == 1 && self.cover[l] != 0 {
                let at = self.place(l);
                for s in 0..self.samples {
                    if self.cover[l] >> s & 1 == 1 && sample.is_none_or(|n| n == s) {
                        self.colour[at + s] = c[l];
                    }
                }
            }
        }
    }
    fn tile(&mut self, sample: usize) -> V {
        std::array::from_fn(|l| if l < self.lanes && self.cover[l] != 0 { self.colour[self.place(l) + sample.min(self.samples - 1)] } else { 0 })
    }
    fn texel(&mut self, config: &[u32], s: &V, t: &V, b: Option<&V>) -> V {
        let picture = self.soft.picture(self.memory, config[0], config[1]);
        picture.sample(config[1], config.len() > 2 && config[2] & 1 == 1, s, t, b)
    }
    fn pixel(&self, axis: usize) -> V {
        self.pixel.map(|p| p[axis] as u32)
    }
    fn reversed(&self) -> V {
        self.reverse
    }
}
impl<'a> Strip<'a> {
    fn place(&self, l: usize) -> usize {
        let [x, y] = self.pixel[l];
        ((y - self.rows[0]) * self.width + x) as usize * self.samples
    }
    fn shade(&mut self, draw: &Draw) {
        if self.lanes == 0 {
            return;
        }
        for l in self.lanes..LANES {
            for v in &mut self.varyings {
                v[l] = v[l & 3];
            }
            self.w[l] = self.w[l & 3];
            self.cover[l] = 0;
        }
        self.next = 0;
        self.config = draw.config;
        let start = (draw.shader.streams[0] - self.soft.base) as usize;
        let (w, z) = (self.w, self.z);
        run(&draw.shader.fs, &self.memory[start..], w, z, self);
        self.work.pixel_cycles += draw.shader.fs.len() * 4;
        self.lanes = 0;
    }
    fn triangle(&mut self, t: &Triangle) {
        let [[x0, x1], [y0, y1]] = t.bounds;
        let (y0, y1) = (y0.max(self.rows[0]), y1.min(self.rows[1]));
        let many = self.samples == 4;
        self.varyings.resize(t.varyings.len(), [0; LANES]);
        let mut seen = false;
        let value = |p: &Plane, x: f32, y: f32| p[0] + p[1] * (x - t.origin[0]) + p[2] * (y - t.origin[1]);
        for y in (y0 & !1..y1).step_by(2) {
            for x in (x0 & !1..x1).step_by(2) {
                let mut cover = [0u8; 4];
                for (l, cover) in cover.iter_mut().enumerate() {
                    let (px, py) = (x + (l as i32 & 1), y + (l as i32 >> 1));
                    if px < x0 || px >= x1 || py < y0 || py >= y1 {
                        continue;
                    }
                    for s in 0..self.samples {
                        let [sx, sy] = if many { SAMPLES[s] } else { [8, 8] };
                        let (qx, qy) = ((px * 16 + sx) as i64, (py * 16 + sy) as i64);
                        if t.edges.iter().all(|[a, b, c]| a * qx + b * qy + c >= 0) {
                            *cover |= 1 << s;
                        }
                    }
                }
                if cover == [0; 4] {
                    continue;
                }
                seen = true;
                // Early Z. The block's has less resolution than this one.
                if t.draw.config & crate::gpu::EARLY_Z != 0
                    && (0..4).all(|l| {
                        let (px, py) = (x + (l as i32 & 1), y + (l as i32 >> 1));
                        (0..self.samples).filter(|s| cover[l] >> s & 1 == 1).all(|s| {
                            let [sx, sy] = if many { SAMPLES[s] } else { [8, 8] };
                            let z = value(&t.z, px as f32 + sx as f32 / 16.0, py as f32 + sy as f32 / 16.0).clamp(0.0, 1.0);
                            (z as f64 * 16777215.0) as u32 > self.depth[((py - self.rows[0]) * self.width + px) as usize * self.samples + s]
                        })
                    })
                {
                    continue;
                }
                for (l, cover) in cover.into_iter().enumerate() {
                    let n = self.lanes + l;
                    let (px, py) = (x + (l as i32 & 1), y + (l as i32 >> 1));
                    let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                    self.pixel[n] = [px, py];
                    self.reverse[n] = t.reverse as u32;
                    self.cover[n] = cover;
                    self.work.pixels += (cover != 0) as usize;
                    self.w[n] = (1.0 / value(&t.inv, cx, cy)).to_bits();
                    let depth = |x: f32, y: f32| (value(&t.z, x, y).clamp(0.0, 1.0) as f64 * 16777215.0) as u32;
                    self.z[n] = depth(cx, cy);
                    for s in 0..self.samples {
                        let [sx, sy] = if many { SAMPLES[s] } else { [8, 8] };
                        self.sample_z[n][s] = depth(px as f32 + sx as f32 / 16.0, py as f32 + sy as f32 / 16.0);
                    }
                    for (v, p) in self.varyings.iter_mut().zip(&t.varyings) {
                        v[n] = value(p, cx, cy).to_bits();
                    }
                }
                self.lanes += 4;
                if self.lanes == LANES {
                    self.shade(t.draw);
                }
            }
        }
        self.work.seen += seen as usize;
        if t.draw.shader.blends {
            self.shade(t.draw);
        }
    }
}

impl Soft {
    /// `base` is the bus address of the memory's first byte.
    pub fn new(base: u32) -> Self {
        Self { base, pictures: Default::default(), shaders: Default::default() }
    }
    /// The texels at this address have changed: `p0` is a sampler's first word.
    pub fn forget(&self, p0: u32) {
        self.pictures.lock().unwrap().retain(|key, _| key[0] & !0xfff != p0 & !0xfff);
    }
    fn picture(&self, memory: &[u8], p0: u32, p1: u32) -> Arc<Picture> {
        thread_local!(static LAST: std::cell::RefCell<HashMap<[u32; 2], std::sync::Weak<Picture>>> = Default::default());
        LAST.with(|last| {
            let mut last = last.borrow_mut();
            if let Some(found) = last.get(&[p0, p1]).and_then(|p| p.upgrade()) {
                return found;
            }
            let found = self.pictures.lock().unwrap().entry([p0, p1]).or_insert_with(|| Arc::new(Picture::read(memory, self.base, p0, p1))).clone();
            last.insert([p0, p1], Arc::downgrade(&found));
            found
        })
    }
    fn code(&self, memory: &[u8], bus: u32) -> Arc<(Vec<Inst>, bool)> {
        self.shaders.lock().unwrap().entry(bus).or_insert_with(|| {
            let code = program(&memory[(bus - self.base) as usize..]);
            fits(&code);
            let blends = code.iter().any(|i| i.sig == LOAD_COLOUR || i.sig == LOAD_COLOUR_END);
            Arc::new((code, blends))
        }).clone()
    }
    fn shader(&self, memory: &[u8], record: u32) -> Shader {
        let count = if record & 7 == 0 { 8 } else { record & 7 } as usize;
        let r = &memory[((record & !15) - self.base) as usize..];
        let word = |n: usize| u32::from_le_bytes(r[n..n + 4].try_into().unwrap());
        let arrays = [(14, 6), (26, 7)].map(|(at, place)| {
            let mut found: Vec<(u8, (u32, u32, u32))> = (0..count)
                .filter(|n| r[at] >> n & 1 == 1)
                .map(|n| {
                    let entry = 36 + 8 * n;
                    (r[entry + place], (word(entry), r[entry + 5] as u32, (r[entry + 4] as u32 + 1) / 4))
                })
                .collect();
            found.sort();
            found.into_iter().map(|(_, a)| a).collect()
        });
        let [fs, vs, cs] = [4, 16, 28].map(|n| self.code(memory, word(n)));
        let copy = |code: &[Inst]| code.iter().map(|i| Inst { ..*i }).collect::<Vec<_>>();
        Shader { blends: fs.1, fs: copy(&fs.0), vs: copy(&vs.0), cs: copy(&cs.0), varyings: r[3] as usize, sized: r[0] >> 1 & 1 == 1, streams: [8, 20, 32].map(word), arrays }
    }
    fn vertices(&self, memory: &[u8], draw: &Draw, offset: [f32; 2], work: &mut Work) -> (Vec<u32>, Vec<Vertex>) {
        let shader = &draw.shader;
        let list: Vec<u32> = match draw.indices {
            Some(bus) => memory[(bus - self.base) as usize..][..draw.count as usize * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect(),
            None => (0..draw.count).collect(),
        };
        let mut used = list.clone();
        used.sort_unstable();
        used.dedup();
        let mut made = vec![Vertex::default(); used.last().map_or(0, |n| *n as usize + 1)];
        for group in used.chunks(LANES) {
            let rows = [0, 1].map(|p| {
                shader.arrays[p]
                    .iter()
                    .flat_map(|&(bus, stride, words)| (0..words).map(move |w| (bus + w * 4, stride)))
                    .map(|(bus, stride)| -> V {
                        std::array::from_fn(|l| {
                            let at = (bus + stride * group[l.min(group.len() - 1)] - self.base) as usize;
                            u32::from_le_bytes(memory[at..at + 4].try_into().unwrap())
                        })
                    })
                    .collect::<Vec<V>>()
            });
            let [vs, cs] = [(&shader.vs, 1, 0), (&shader.cs, 2, 1)].map(|(code, stream, p)| {
                let mut around = Rows { rows: rows[p].iter(), out: Vec::new() };
                run(code, &memory[(shader.streams[stream] - self.base) as usize..], [0; LANES], [0; LANES], &mut around);
                around.out
            });
            work.vertices += group.len();
            work.vertex_cycles += (shader.vs.len() + shader.cs.len()) * 4;
            for (l, &n) in group.iter().enumerate() {
                let place = |xy: u32| [xy as u16 as i16 as f32 / 16.0 + offset[0], (xy >> 16) as u16 as i16 as f32 / 16.0 + offset[1]];
                debug_assert_eq!(vs[0][l], cs[4][l], "the two vertex programs differ");
                let size = shader.sized as usize;
                made[n as usize] = Vertex {
                    clip: std::array::from_fn(|k| f(cs[k][l])),
                    at: place(vs[0][l]),
                    z: f(vs[1][l]),
                    inv: f(vs[2][l]),
                    size: if size == 1 { f(vs[3][l]) } else { 0.0 },
                    varyings: vs[3 + size..].iter().map(|row| f(row[l])).collect(),
                };
            }
        }
        (list, made)
    }
    /// Draws what the binning list holds as the rendering list says.
    pub fn run(&self, map: &Mapping, [bin, render]: [List; 2]) -> Work {
        let memory = map.bytes();
        let part = |l: List| Reader(&memory[(l.start - self.base) as usize..(l.end - self.base) as usize]);
        let mut r = part(render);
        assert_eq!(r.u8(), cl::CLEAR_COLORS);
        let (clear, _, _, _) = (r.u32(), r.u32(), r.u32(), r.u8());
        assert_eq!(r.u8(), cl::TILE_RENDERING_MODE);
        let (target, row, height, flags) = (r.u32(), r.u16(), r.u16(), r.u16());
        let samples = if flags & 1 == 1 { 4 } else { 1 };
        let tiled = flags >> 6 & 1 == 1;

        let mut r = part(bin);
        let mut draws: Vec<Draw> = Vec::new();
        let (mut clip, mut offset, mut config, mut line) = ([[0; 2]; 2], [0.0; 2], 0, 1.0);
        // The first window is the picture's; a pass may narrow it for its draws.
        let mut window = None;
        let mut scaling = [0.0f32; 4];
        let mut shader = None;
        while !r.0.is_empty() {
            match r.u8() {
                cl::TILE_BINNING_MODE => r.0 = &r.0[15..],
                cl::START_TILE_BINNING | cl::INCREMENT_SEMAPHORE | cl::FLUSH => {}
                cl::PRIMITIVE_LIST_FORMAT => drop(r.u8()),
                cl::CLIP_WINDOW => {
                    let [x, y, w, h] = [0; 4].map(|_| r.u16());
                    clip = [[x, x + w], [y, y + h]];
                    window.get_or_insert(clip);
                }
                cl::VIEWPORT_OFFSET => offset = [0; 2].map(|_| r.u16() as i16 as f32 / 16.0),
                cl::CLIPPER_XY_SCALING => (scaling[0], scaling[1]) = (r.f32(), r.f32()),
                cl::CLIPPER_Z_SCALING => (scaling[2], scaling[3]) = (r.f32(), r.f32()),
                cl::CONFIGURATION_BITS => config = r.u16() as u32 | (r.u8() as u32) << 16,
                cl::LINE_WIDTH => line = r.f32(),
                cl::GL_SHADER_STATE => shader = Some(Arc::new(self.shader(memory, r.u32()))),
                op @ (cl::INDEXED_PRIMITIVES | cl::ARRAY_PRIMITIVES) => {
                    let (shape, count, first) = (r.u8() & 15, r.u32(), r.u32());
                    let indices = (op == cl::INDEXED_PRIMITIVES).then_some(first);
                    if indices.is_some() {
                        r.u32();
                    }
                    draws.push(Draw { shader: shader.clone().expect("a shader"), shape, indices, count, config, line, clip });
                }
                other => panic!("control record {other}"),
            }
        }

        let window = window.expect("a window");
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let next = AtomicUsize::new(0);
        let made: Vec<Mutex<Vec<Triangle>>> = draws.iter().map(|_| Mutex::new(Vec::new())).collect();
        let total = Mutex::new(Work::default());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(draw) = draws.get(n) else { return };
                    let mut work = Work::default();
                    let (list, vertices) = self.vertices(memory, draw, offset, &mut work);
                    let triangles = assemble(draw, &list, &vertices, scaling, offset);
                    work.triangles = if draw.shape == 4 { list.len() / 3 } else { 0 };
                    *made[n].lock().unwrap() = triangles;
                    total.lock().unwrap().add(&work);
                });
            }
        });
        let made: Vec<Vec<Triangle>> = made.into_iter().map(|m| m.into_inner().unwrap()).collect();
        // Strips two tiles high, each by one worker.
        const HIGH: i32 = 32;
        let next = AtomicUsize::new(0);
        let busy = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let n = next.fetch_add(1, Ordering::Relaxed) as i32;
                    let rows = [window[1][0].max(n * HIGH), window[1][1].min((n + 1) * HIGH)];
                    if n * HIGH >= height {
                        return;
                    }
                    if rows[0] >= rows[1] {
                        continue;
                    }
                    let start = std::time::Instant::now();
                    let cells = (row * (rows[1] - rows[0])) as usize * samples;
                    let mut strip = Strip {
                        soft: self, memory, width: row, rows, samples, colour: vec![clear; cells], depth: vec![0xff_ffff; cells], lanes: 0, pixel: [[0; 2]; LANES], reverse: [0; LANES], cover: [0; LANES],
                        w: [0; LANES], z: [0; LANES], sample_z: [[0; 4]; LANES], varyings: Vec::new(), next: 0, config: 0, work: Work::default(),
                    };
                    for (draw, triangles) in draws.iter().zip(&made) {
                        for t in triangles {
                            if t.bounds[1][0] < rows[1] && t.bounds[1][1] > rows[0] {
                                strip.triangle(t);
                            }
                        }
                        strip.shade(draw);
                    }
                    for y in rows[0]..rows[1] {
                        for x in window[0][0]..window[0][1] {
                            let at = ((y - rows[0]) * row + x) as usize * samples;
                            let sum = |shift: u32| strip.colour[at..at + samples].iter().map(|c| c >> shift & 255).sum::<u32>();
                            let c = if samples == 1 { strip.colour[at] } else { [0, 8, 16, 24].into_iter().fold(0, |w, s| w | ((sum(s) + 2) / 4) << s) };
                            let to = if tiled { texture::place(Format::Rgba8888, [row as usize, height as usize], x as usize, y as usize) } else { (y * row + x) as usize * 4 };
                            map.write((target - self.base) as usize + to, c);
                        }
                    }
                    total.lock().unwrap().add(&strip.work);
                    busy.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
                });
            }
        });
        self.forget(target);
        total.into_inner().unwrap()
    }
}
impl Work {
    pub fn add(&mut self, o: &Work) {
        self.vertices += o.vertices;
        self.triangles += o.triangles;
        self.seen += o.seen;
        self.pixels += o.pixels;
        self.vertex_cycles += o.vertex_cycles;
        self.pixel_cycles += o.pixel_cycles;
    }
}

/// Clips and sets up a draw's primitives. Lines and points become two triangles.
fn assemble<'a>(draw: &'a Draw, list: &[u32], vertices: &[Vertex], scaling: [f32; 4], offset: [f32; 2]) -> Vec<Triangle<'a>> {
    let mut out = Vec::new();
    let v = |n: u32| &vertices[n as usize];
    match draw.shape {
        4 => {
            for t in list.chunks_exact(3) {
                polygon(&mut out, draw, [v(t[0]), v(t[1]), v(t[2])], scaling, offset);
            }
        }
        1..=3 => {
            let pairs: Vec<[u32; 2]> = match draw.shape {
                1 => list.chunks_exact(2).map(|p| [p[0], p[1]]).collect(),
                _ => (0..list.len() - (draw.shape == 3) as usize).map(|n| [list[n], list[(n + 1) % list.len()]]).collect(),
            };
            for [a, b] in pairs {
                let (a, b) = (v(a), v(b));
                if a.clip[3] <= 0.05 || b.clip[3] <= 0.05 {
                    continue;
                }
                let (dx, dy) = (b.at[0] - a.at[0], b.at[1] - a.at[1]);
                let k = draw.line * 0.5 / dx.hypot(dy).max(1e-3);
                let side = |p: &Vertex, s: f32| Vertex { at: [p.at[0] - dy * k * s, p.at[1] + dx * k * s], ..p.with(&[s * 0.5 + 0.5]) };
                let q = [side(a, 1.0), side(a, -1.0), side(b, 1.0), side(b, -1.0)];
                setup(&mut out, draw, [&q[0], &q[1], &q[2]], true);
                setup(&mut out, draw, [&q[1], &q[2], &q[3]], true);
            }
        }
        _ => {
            for &n in list {
                let p = v(n);
                if p.clip[3] <= 0.05 {
                    continue;
                }
                let corner = |x: f32, y: f32| Vertex { at: [p.at[0] + x * p.size * 0.5, p.at[1] + y * p.size * 0.5], ..p.with(&[x * 0.5 + 0.5, y * 0.5 + 0.5]) };
                let q = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0)];
                setup(&mut out, draw, [&q[0], &q[1], &q[2]], true);
                setup(&mut out, draw, [&q[1], &q[2], &q[3]], true);
            }
        }
    }
    out
}
fn polygon<'a>(out: &mut Vec<Triangle<'a>>, draw: &'a Draw, t: [&Vertex; 3], scaling: [f32; 4], offset: [f32; 2]) {
    // Distances inside the planes: near, far, and a wide guard band.
    let inside = |v: &Vertex| { let [x, y, z, w] = v.clip; [z + w, w - z, x + w * 2.0, w * 2.0 - x, y + w * 2.0, w * 2.0 - y] };
    let d = t.map(inside);
    if (0..6).any(|k| d.iter().all(|d| d[k] < 0.0)) {
        return;
    }
    if d.iter().all(|d| d.iter().all(|&v| v >= 0.0)) {
        return setup(out, draw, t, false);
    }
    let mut shape: Vec<Vertex> = t.iter().map(|v| (*v).clone()).collect();
    for k in 0..6 {
        let mut next = Vec::new();
        for n in 0..shape.len() {
            let (a, b) = (&shape[n], &shape[(n + 1) % shape.len()]);
            let (da, db) = (inside(a)[k], inside(b)[k]);
            if da >= 0.0 {
                next.push(a.clone());
            }
            if (da >= 0.0) != (db >= 0.0) {
                let s = da / (da - db);
                let mix = |a: f32, b: f32| a + (b - a) * s;
                let clip: [f32; 4] = std::array::from_fn(|k| mix(a.clip[k], b.clip[k]));
                let inv = 1.0 / clip[3];
                next.push(Vertex {
                    clip,
                    at: [0, 1].map(|k| clip[k] * inv * scaling[k] / 16.0 + offset[k]),
                    z: clip[2] * inv * scaling[2] + scaling[3],
                    inv,
                    size: 0.0,
                    varyings: a.varyings.iter().zip(&b.varyings).map(|(a, b)| mix(*a, *b)).collect(),
                });
            }
        }
        shape = next;
        if shape.len() < 3 {
            return;
        }
    }
    for n in 1..shape.len() - 1 {
        setup(out, draw, [&shape[0], &shape[n], &shape[n + 1]], false);
    }
}
fn setup<'a>(out: &mut Vec<Triangle<'a>>, draw: &'a Draw, t: [&Vertex; 3], any: bool) {
    let p = t.map(|v| v.at);
    let q = p.map(|p| p.map(|c| (c * 16.0).round() as i64));
    let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
    if area == 0 {
        return;
    }
    // Rows go down in memory: a triangle that is counterclockwise to the viewer
    // has a negative area here, and the hardware calls it the reverse side.
    let front = (area > 0) != (draw.config >> 2 & 1 == 1);
    if !any && draw.config & if front { 1 } else { 2 } == 0 {
        return;
    }
    let sign = area.signum();
    let edges = [[0, 1], [1, 2], [2, 0]].map(|[a, b]| {
        let (a, b) = (q[a], q[b]);
        let (ex, ey) = ((a[1] - b[1]) * sign, (b[0] - a[0]) * sign);
        let c = -(ex * a[0] + ey * a[1]);
        // Of two triangles that share an edge one has the pixels on it.
        let owns = ex > 0 || ex == 0 && ey > 0;
        [ex, ey, if owns { c } else { c - 1 }]
    });
    let bound = |k: usize| {
        let (low, high) = (p.iter().map(|p| p[k]).fold(f32::MAX, f32::min), p.iter().map(|p| p[k]).fold(f32::MIN, f32::max));
        [(low.floor() as i32).max(draw.clip[k][0]), (high.ceil() as i32 + 1).min(draw.clip[k][1])]
    };
    let bounds = [bound(0), bound(1)];
    if bounds.iter().any(|b| b[0] >= b[1]) {
        return;
    }
    let area = area as f32 / 256.0;
    let over = |f: &dyn Fn(&Vertex) -> f32| plane(p, t.map(f), area);
    // The rasteriser's own come first: one for a line, two for a point.
    let own = match draw.shape { 0 => 2, 1..=3 => 1, _ => 0 };
    let varyings = (0..(own + draw.shader.varyings).min(t[0].varyings.len())).map(|k| over(&|v| v.varyings[k] * v.inv)).collect();
    out.push(Triangle { edges, z: over(&|v| v.z), inv: over(&|v| v.inv), varyings, bounds, draw, reverse: !front, origin: p[0] });
}

/// Textures without detail, to see the vertices' own light.
fn flat() -> bool {
    static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAT.get_or_init(|| std::env::var("FLAT").is_ok())
}
