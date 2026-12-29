//! What the block does per second: pixels, instructions, texels, triangles.
use crate::{
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Tiles},
    kms::Panel,
    mem::{DevMem, Heap},
    texture::{self, Sampler, Texture},
    v3d::{V3d, COUNTERS},
};
use std::{
    io,
    time::{Duration, Instant},
};

pub struct Rig {
    pub v3d: V3d,
    pub heap: Heap,
    pub panel: Panel,
}
impl Rig {
    pub fn new(size: usize) -> io::Result<Self> {
        let mem = DevMem::open()?;
        let v3d = V3d::open(&mem)?;
        let heap = Heap::new(size)?;
        let panel = Panel::open(3)?;
        Ok(Self { v3d, heap, panel })
    }
    /// `VC4RT_HANG=<file>` keeps the GPU's memory as it is when a list does not end, the first time: `V3d::state` says
    /// where in it both lists were.
    pub fn kept<T>(&self, done: io::Result<T>) -> io::Result<T> {
        if let (Err(error), Ok(path)) = (&done, std::env::var("VC4RT_HANG")) {
            if error.kind() == io::ErrorKind::TimedOut && !std::path::Path::new(&path).exists() {
                eprintln!("{path}:{}", self.heap.keep(&path)?);
            }
        }
        done
    }
    /// Runs both lists to the end of the frame: milliseconds to the end of
    /// binning and to the end of the frame.
    pub fn run(&self, lists: [List; 2]) -> io::Result<[f32; 2]> {
        alone(&self.v3d, lists)
    }
}
pub fn alone(v3d: &V3d, [bin, render]: [List; 2]) -> io::Result<[f32; 2]> {
    v3d.clear_caches();
    let (flush, frame) = (v3d.flushes().wrapping_add(1), v3d.frames().wrapping_add(1));
    let start = Instant::now();
    v3d.run(0, bin.start, bin.end);
    v3d.run(1, render.start, render.end);
    while v3d.flushes() != flush && v3d.frames() != frame && start.elapsed() < Duration::from_millis(500) {}
    let binned = start.elapsed();
    v3d.wait_frame(frame, Duration::from_millis(1500))?;
    Ok([binned, start.elapsed()].map(|t| t.as_secs_f32() * 1e3))
}

/// How the triangles of `cloud` lie in memory and on the screen.
#[derive(Clone, Copy)]
struct Cloud {
    /// Vertices in the order the triangles use them, or anywhere.
    ordered: bool,
    /// Neighbours have vertices in common.
    shared: bool,
    /// Pixels along a triangle's side.
    side: f32,
    /// Clip x of the middle: 0 is on the screen, 4 is beside it.
    middle: f32,
    /// Bits 30 and 31 of the vertices' addresses.
    alias: u32,
}
/// `count` triangles in strips of 32 cells, all over the screen.
fn cloud(heap: &mut Heap, count: u32, c: Cloud) -> io::Result<Mesh> {
    let mut random = 2463534242u32;
    let mut next = move || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    let (mut places, mut indices) = (Vec::<[f32; 2]>::new(), Vec::<u16>::new());
    let step = [c.side * 2.0 / 720.0, c.side * 2.0 / 1280.0];
    while indices.len() < count as usize * 3 {
        let from = [c.middle + next() as f32 / u32::MAX as f32 * 1.8 - 0.9, next() as f32 / u32::MAX as f32 * 1.8 - 0.9];
        let first = places.len() as u16;
        let at = |x: u32, y: u32| [from[0] + (x % 8) as f32 * step[0], from[1] - (y + x / 8 * 2) as f32 * step[1]];
        for x in 0..32 {
            let cell = [at(x, 0), at(x, 1), at(x % 8 + 1 + x / 8 * 8, 0), at(x % 8 + 1 + x / 8 * 8, 1)];
            if c.shared {
                if x % 8 == 0 {
                    places.extend([cell[0], cell[1]]);
                }
                let k = places.len() as u16;
                places.extend([cell[2], cell[3]]);
                indices.extend([k - 2, k - 1, k, k, k - 1, k + 1]);
            } else {
                let k = places.len() as u16;
                places.extend([cell[0], cell[1], cell[2], cell[2], cell[1], cell[3]]);
                indices.extend(k..k + 6);
            }
        }
        assert!(places.len() < 65536, "from {first}");
    }
    let mut order: Vec<usize> = (0..places.len()).collect();
    if !c.ordered {
        for n in (1..order.len()).rev() {
            order.swap(n, next() as usize % (n + 1));
        }
    }
    let mut vertices = vec![0u8; places.len() * 20];
    for (n, p) in places.iter().enumerate() {
        for (k, value) in [p[0], p[1], 0.0, 0.5, 0.5].iter().enumerate() {
            vertices[order[n] * 20 + k * 4..][..4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let indices: Vec<u8> = indices.iter().flat_map(|&n| (order[n as usize] as u16).to_le_bytes()).collect();
    let bus = heap.upload(&vertices, 4096)?.bus & 0x3fff_ffff | c.alias;
    Ok(Mesh { vertices: bus, indices: heap.upload(&indices, 16)?.bus, stride: 20, count: indices.len() as u32 / 2, last: places.len() as u32 - 1, ..Default::default() })
}

/// A grid of `n` by `m` cells over the whole screen: x, y, z, u, v.
fn grid(heap: &mut Heap, n: u32, m: u32) -> io::Result<Mesh> {
    let mut vertices = Vec::new();
    for y in 0..=m {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / m as f32);
            for value in [u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, u, v] {
                vertices.extend(value.to_le_bytes());
            }
        }
    }
    let mut indices = Vec::new();
    for y in 0..m {
        for x in 0..n {
            let at = y * (n + 1) + x;
            for i in [at, at + n + 1, at + 1, at + 1, at + n + 1, at + n + 2] {
                indices.extend((i as u16).to_le_bytes());
            }
        }
    }
    Ok(Mesh { vertices: heap.upload(&vertices, 16)?.bus, indices: heap.upload(&indices, 16)?.bus, stride: 20, count: n * m * 6, last: (n + 1) * (m + 1) - 1, ..Default::default() })
}

/// The picture as it lies on the panel, `row` pixels to a line, turned upright,
/// as rgb.
pub fn upright(pixels: &[u8], row: usize, [w, h]: [u32; 2], turn: f32) -> ([u32; 2], Vec<u8>) {
    let (w, h) = (w as usize, h as usize);
    let texel = |x: usize, y: usize| &pixels[(y * row + x) * 4..][..3];
    if turn == 0.0 {
        return ([w as u32, h as u32], (0..w * h).flat_map(|n| texel(n % w, n / w)).copied().collect());
    }
    // With a turn of 1 the picture's top is at the panel's right edge.
    let place = |x: usize, y: usize| if turn > 0.0 { (w - 1 - y, x) } else { (y, h - 1 - x) };
    let made = (0..w * h).flat_map(|n| { let (x, y) = place(n % h, n / h); texel(x, y) }).copied().collect();
    ([h as u32, w as u32], made)
}

pub fn write_ppm(path: &str, size: [u32; 2], pitch: u32, pixels: &[u8]) -> io::Result<()> {
    let mut out = format!("P6\n{} {}\n255\n", size[0], size[1]).into_bytes();
    for row in pixels.chunks_exact(pitch as usize) {
        for p in row[..size[0] as usize * 4].chunks_exact(4) {
            out.extend(&p[..3]);
        }
    }
    std::fs::write(path, out)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut rig = Rig::new(64 << 20)?;
    let bundle = Bundle::load(&std::fs::read("bench.qpu")?, &mut rig.heap)?;
    let mut env = Env::new(&bundle);
    env.set(&bundle, "k", 0.31);
    if let Some(n) = bundle.name("color") {
        env.values[n] = 0xff20_8040;
    }
    let size = [512u32, 512];
    let rgba: Vec<u8> = (0..size[1])
        .flat_map(|y| (0..size[0]).flat_map(move |x| if (x / 32 + y / 32) % 2 == 0 { [x as u8 / 2 + 60, y as u8 / 2 + 60, 60, 255] } else { [240, 230, 200, 255] }))
        .collect();
    let map = Texture::new(texture::Format::Rgba8888, size, &texture::mipmaps(size, &rgba));
    let at = rig.heap.upload(&map.data, 4096)?;
    // The same picture in each format; ETC1 blocks here hold noise, which costs
    // the same to read.
    let levels = texture::mipmaps(size, &rgba);
    let rgb565: Vec<Vec<u8>> = levels.iter().map(|l| l.chunks_exact(4).flat_map(|p| ((p[0] as u16 >> 3) << 11 | (p[1] as u16 >> 2) << 5 | p[2] as u16 >> 3).to_le_bytes()).collect()).collect();
    let etc1: Vec<Vec<u8>> = (0..levels.len()).map(|n| (0..(size[0] as usize >> n).div_ceil(4).pow(2) * 8).map(|i| (i * 37 >> 3) as u8).collect()).collect();
    let mut maps = vec![("rgba8", map.config(at.bus, Sampler::default())), ("rgba8 bilinear", map.config(at.bus, Sampler { bilinear: true, ..Default::default() }))];
    for (name, format, levels) in [("rgb565", texture::Format::Rgb565, rgb565), ("etc1", texture::Format::Etc1, etc1)] {
        let map = Texture::new(format, size, &levels);
        let at = rig.heap.upload(&map.data, 4096)?;
        maps.push((name, map.config(at.bus, Sampler::default())));
        if name == "etc1" {
            maps.push(("etc1 bilinear", map.config(at.bus, Sampler { bilinear: true, ..Default::default() })));
        }
    }
    let slot = bundle.name("map").unwrap();
    env.textures[slot] = maps[0].1;

    let tiles = Tiles::new(&mut rig.heap, 8 << 20)?;
    let mut arena = Arena::new(&mut rig.heap, 4 << 20)?;
    let quad = grid(&mut rig.heap, 1, 1)?;
    let fine = grid(&mut rig.heap, 180, 320)?;
    let mut page = 0;
    let mut one = |rig: &mut Rig, env: &mut Env, name: &str, mesh: &Mesh, layers: usize, config: u32, scale: f32, shot: bool| -> io::Result<f32> {
        let target = rig.panel.target(page);
        let mut best = [f32::MAX; 2];
        let mut counters = [0; 16];
        let mut triangles = 0;
        for _ in 0..3 {
            arena.reset();
            let mut pass = Pass::new(target, &tiles);
            pass.view(&bundle, env);
            env.set(&bundle, "texScale", scale);
            pass.config(config);
            for _ in 0..layers {
                pass.draw(&mut arena, &bundle.materials[bundle.material(name)], env, mesh)?;
            }
            triangles = pass.triangles;
            let lists = pass.finish(&rig.heap.map, &mut arena, &tiles, 0xff30_2010)?;
            rig.v3d.start_counters();
            let took = rig.run(lists)?;
            if took[1] < best[1] {
                best = took;
                counters = rig.v3d.counters();
            }
        }
        let pixels = (target.size[0] * target.size[1]) as f32 * layers as f32;
        println!("{name:<7} x{layers} {triangles:>6} tris scale {scale:<4} bin {:>6.2} ms, frame {:>7.2} ms, {:>6.0} Mpix/s", best[0], best[1], pixels / best[1] / 1e3);
        let text: Vec<String> = COUNTERS.iter().zip(counters).filter(|(_, n)| *n > 0).map(|((_, name), n)| format!("{name} {:.2}M", n as f32 / 1e6)).collect();
        println!("        {}", text.join(", "));
        rig.panel.flip(page)?;
        rig.panel.wait()?;
        if shot {
            let pixels = rig.panel.pixels(page)?;
            write_ppm(&format!("out/{name}.ppm"), rig.panel.size, rig.panel.pitch, &pixels)?;
        }
        page ^= 1;
        Ok(best[1])
    };
    let plain = gpu::FRONT | gpu::BACK | gpu::ALWAYS;
    let only = args.first();
    let want = |name: &str| only.is_none_or(|o| o == name);
    if want("fill") {
        for layers in [1, 4] {
            one(&mut rig, &mut env, "flat", &quad, layers, plain, 1.0, layers == 1)?;
        }
        one(&mut rig, &mut env, "ramp", &quad, 1, plain, 1.0, true)?;
        one(&mut rig, &mut env, "ramp", &quad, 4, plain, 1.0, false)?;
    }
    if want("alu") {
        for name in ["alu16", "alu64", "alu128"] {
            one(&mut rig, &mut env, name, &quad, 1, plain, 1.0, name == "alu16")?;
        }
    }
    if want("tex") {
        for &(format, config) in &maps {
            println!("-- {format}");
            env.textures[slot] = config;
            for scale in [0.5, 2.0, 16.0] {
                one(&mut rig, &mut env, "tex1", &quad, 1, plain, scale, false)?;
            }
            one(&mut rig, &mut env, "tex4", &quad, 1, plain, 2.0, format == "rgb565")?;
        }
    }
    if want("tri") {
        one(&mut rig, &mut env, "ramp", &fine, 1, plain, 1.0, false)?;
        one(&mut rig, &mut env, "ramp", &fine, 2, gpu::FRONT | gpu::BACK | gpu::OPAQUE, 1.0, false)?;
        one(&mut rig, &mut env, "ramp", &fine, 2, gpu::OPAQUE, 1.0, false)?;
        one(&mut rig, &mut env, "ramp", &quad, 4, gpu::FRONT | gpu::BACK | (gpu::OPAQUE & !gpu::LESS_EQUAL) | (1 << 12), 1.0, false)?;
    }
    // What a triangle costs the binner, by where it is and how it lies in memory.
    if want("bin") {
        let base = Cloud { ordered: true, shared: true, side: 4.0, middle: 0.0, alias: 0xc000_0000 };
        for (name, c) in [
            ("4 pixels", base),
            ("beside the screen", Cloud { middle: 4.0, ..base }),
            ("1 pixel", Cloud { side: 1.0, ..base }),
            ("16 pixels", Cloud { side: 16.0, ..base }),
            ("vertices anywhere", Cloud { ordered: false, ..base }),
            ("vertices anywhere, beside", Cloud { ordered: false, middle: 4.0, ..base }),
            ("no vertex shared", Cloud { shared: false, ..base }),
            ("no vertex shared, beside", Cloud { shared: false, middle: 4.0, ..base }),
            ("alias 4", Cloud { alias: 0x4000_0000, ..base }),
            ("alias 4, anywhere", Cloud { alias: 0x4000_0000, ordered: false, ..base }),
            ("alias 8", Cloud { alias: 0x8000_0000, ..base }),
            ("alias 0", Cloud { alias: 0, ..base }),
        ] {
            println!("-- {name}");
            let mesh = cloud(&mut rig.heap, 10_000, c)?;
            one(&mut rig, &mut env, "ramp", &mesh, 4, plain, 1.0, false)?;
        }
        println!("-- 4 pixels, facing away");
        let mesh = cloud(&mut rig.heap, 10_000, base)?;
        one(&mut rig, &mut env, "ramp", &mesh, 4, gpu::OPAQUE | gpu::FRONT, 1.0, false)?;
        one(&mut rig, &mut env, "ramp", &mesh, 4, gpu::OPAQUE | gpu::BACK, 1.0, false)?;
    }
    println!("heap used {:.1} MB", rig.heap.used() as f32 / 1e6);
    Ok(())
}
