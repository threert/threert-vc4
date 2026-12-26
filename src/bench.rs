//! What the block does per second: pixels, instructions, texels, triangles.
use crate::{
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Target, Tiles},
    kms::Panel,
    mem::{DevMem, Firmware},
    texture::{self, Sampler, Texture},
    v3d::{V3d, COUNTERS},
};
use std::{
    io,
    time::{Duration, Instant},
};

pub struct Rig {
    pub v3d: V3d,
    pub heap: Firmware,
    pub panel: Panel,
}
impl Rig {
    pub fn new(size: usize) -> io::Result<Self> {
        let mem = DevMem::open()?;
        let v3d = V3d::open(&mem)?;
        let heap = Firmware::new(&mem, size)?;
        let panel = Panel::open(&mem, 2)?;
        Ok(Self { v3d, heap, panel })
    }
    /// Runs both lists to the end of the frame: milliseconds to the end of
    /// binning and to the end of the frame.
    pub fn run(&self, [bin, render]: [List; 2]) -> io::Result<[f32; 2]> {
        self.v3d.clear_caches();
        let (flush, frame) = (self.v3d.flushes().wrapping_add(1), self.v3d.frames().wrapping_add(1));
        let start = Instant::now();
        self.v3d.run(0, bin.start, bin.end);
        self.v3d.run(1, render.start, render.end);
        while self.v3d.flushes() != flush && self.v3d.frames() != frame && start.elapsed() < Duration::from_millis(500) {}
        let binned = start.elapsed();
        self.v3d.wait_frame(frame, Duration::from_millis(1500))?;
        Ok([binned, start.elapsed()].map(|t| t.as_secs_f32() * 1e3))
    }
}

/// A grid of `n` by `m` cells over the whole screen: x, y, z, u, v.
fn grid(heap: &mut Firmware, n: u32, m: u32) -> io::Result<Mesh> {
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
    Ok(Mesh { vertices: heap.upload(&vertices, 16)?.bus, indices: heap.upload(&indices, 16)?.bus, count: n * m * 6, last: (n + 1) * (m + 1) - 1 })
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
        let target = Target { bus: rig.panel.pages[page].bus, size: rig.panel.size, multisample: false };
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
                pass.draw(&rig.heap.map, &mut arena, &bundle.materials[bundle.material(name)], env, mesh)?;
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
    println!("heap used {:.1} MB", rig.heap.used() as f32 / 1e6);
    Ok(())
}
