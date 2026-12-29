mod bench;
mod bundle;
#[allow(dead_code)]
mod cl;
mod etc1;
mod gpu;
mod kms;
mod mem;
mod play;
mod replay;
mod soft;
mod still;
mod texture;
mod three;
mod touch;
mod ui;
mod v3d;

use cl::Cl;
use std::{
    io,
    os::unix::process::CommandExt,
    time::{Duration, Instant},
};

/// Clears `size` to `rgba` through the tile buffer: no binning, no shader.
fn clear_list(target: u32, size: [u32; 2], rgba: u32) -> Cl {
    let mut cl = Cl::default();
    cl.u8(cl::CLEAR_COLORS).u32(rgba).u32(rgba).u32(0x00ff_ffff).u8(0);
    // Linear rgba8888, no multisampling.
    cl.u8(cl::TILE_RENDERING_MODE).u32(target).u16(size[0] as u16).u16(size[1] as u16).u16(1 << 2);
    // The clear colours reach the tile buffer after a first store.
    cl.u8(cl::TILE_COORDINATES).u8(0).u8(0);
    cl.u8(cl::STORE_TILE_BUFFER_GENERAL).u16(0).u32(0);
    let tiles = size.map(|n| n.div_ceil(64));
    for y in 0..tiles[1] {
        for x in 0..tiles[0] {
            cl.u8(cl::TILE_COORDINATES).u8(x as u8).u8(y as u8);
            let last = x + 1 == tiles[0] && y + 1 == tiles[1];
            cl.u8(if last { cl::STORE_MS_TILE_BUFFER_AND_EOF } else { cl::STORE_MS_TILE_BUFFER });
        }
    }
    cl
}

fn probe() -> io::Result<()> {
    let mem = mem::DevMem::open()?;
    let v3d = v3d::V3d::open(&mem)?;
    println!("ident {:x?}", v3d.ident());
    let mut heap = mem::Heap::new(200 << 20)?;
    println!("GPU memory: {:x?}", heap.pieces());
    let data: Vec<u8> = (0..16 << 20).map(|n: u32| (n * 7 + (n >> 9)) as u8).collect();
    let start = Instant::now();
    let block = heap.upload(&data, 4096)?;
    println!("CPU write {:.0} MB/s", 16.8 / start.elapsed().as_secs_f32());
    let start = Instant::now();
    let same = (0..1 << 18).all(|n| heap.map.read(block.offset + n * 4) == u32::from_le_bytes(data[n * 4..n * 4 + 4].try_into().unwrap()));
    println!("CPU read {:.0} MB/s, same {same}", 1.05 / start.elapsed().as_secs_f32());

    let mut panel = kms::Panel::open(2)?;
    println!("panel {:?} pitch {} pages {:x?}", panel.size, panel.pitch, panel.pages.iter().map(|p| p.bus).collect::<Vec<_>>());
    for (n, rgba) in [0xff20_40ffu32, 0xffff_8020, 0xff40_c040, 0xff30_3030].into_iter().enumerate() {
        let cl = clear_list(panel.pages[n % 2].bus, panel.size, rgba);
        let list = heap.upload(&cl.0, 16)?;
        let next = v3d.frames().wrapping_add(1);
        let start = Instant::now();
        v3d.run(1, list.bus, list.bus + cl.len() as u32);
        v3d.wait_frame(next, Duration::from_millis(500))?;
        let took = start.elapsed();
        let pixels = panel.pixels(n % 2)?;
        let good = pixels.chunks_exact(4).filter(|p| u32::from_le_bytes((*p).try_into().unwrap()) == rgba).count();
        println!("clear {n}: {:.2} ms, {good} of {} pixels", took.as_secs_f32() * 1e3, pixels.len() / 4);
        panel.flip(n % 2)?;
        std::thread::sleep(Duration::from_millis(700));
    }
    Ok(())
}

/// `tex <format> <file.raw>...`: writes `<file.tex>` beside each raw file. One that asks to stay as it is becomes rgba8.
fn pack(args: &[String]) -> io::Result<()> {
    use texture::Format::*;
    let (format, files) = args.split_first().ok_or_else(|| io::Error::other("no format"))?;
    let format = match format.as_str() {
        "rgba8" => Rgba8888,
        "rgb565" => Rgb565,
        "l8" => Luminance,
        "la8" => LuminanceAlpha,
        "etc1" => Etc1,
        other => return Err(io::Error::other(format!("no format {other}"))),
    };
    for path in files {
        let raw = std::fs::read(path)?;
        let made = texture::Texture::from_raw(if texture::plain(&raw) { Rgba8888 } else { format }, &raw);
        let path = path.replace(".raw", ".tex");
        std::fs::write(&path, made.to_file())?;
        println!("{path}: {:?} {:?} {} levels, {:.2} MB", made.format, made.size, made.levels, made.data.len() as f32 / 1e6);
    }
    Ok(())
}

/// A program that has played for so long without an error starts again when the GPU hangs: that takes seconds, and a list
/// that is wrong would have stopped it at once. It hangs again soon at times, so there are a few more tries, that the next
/// program finds counted in `TRIES`.
const PROVEN: Duration = Duration::from_secs(60);
const TRIES: (&str, u32) = ("VC4RT_TRIES", 5);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let start = Instant::now();
    let result = match args.first().map(String::as_str) {
        None | Some("probe") => probe(),
        Some("bench") => bench::run(&args[1..]),
        Some("walk") => play::run(&args[1..]),
        Some("replay") => replay::run(&args[1..]),
        Some("still") => still::run(&args[1..]),
        Some("three") => three::run(&args[1..]),
        Some("record") => three::record(&args[1..]),
        Some("tex") => pack(&args[1..]),
        Some(other) => Err(io::Error::other(format!("no command {other}"))),
    };
    if let Err(error) = result {
        eprintln!("vc4rt: {error}");
        let left = if start.elapsed() > PROVEN { TRIES.1 } else { std::env::var(TRIES.0).ok().and_then(|n| n.parse().ok()).unwrap_or(0) };
        if error.kind() == io::ErrorKind::TimedOut && left > 0 {
            eprintln!("vc4rt: once more, after {:.0} s", start.elapsed().as_secs_f32());
            // This returns only when it fails.
            eprintln!("vc4rt: {}", std::process::Command::new("/proc/self/exe").args(&args).env(TRIES.0, (left - 1).to_string()).exec());
        }
        std::process::exit(1);
    }
}
