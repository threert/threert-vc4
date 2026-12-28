//! Any prepared scene that ThreeRT's console/still/app cooked: the script that comes with it says what each picture
//! shows, and nothing here knows which scene it is.
//!
//! `vc4rt still <dir> at=1,20` writes pictures, with `soft=1` on a computer without the V3D block; without times it plays
//! on the panel.
mod live;
mod scene;
mod script;

use crate::{
    bench::{alone, upright, Rig},
    gpu::Target,
    mem::{Heap, BUS_ALIAS},
    soft::{Soft, Work},
};
use scene::{Frame, Scene};
use script::Pad;
use std::{io, time::Instant};
use threert_still::Meter;

const TICK: f32 = 1.0 / 30.0;
const LOOKS: usize = 3;

struct Setup {
    /// Seconds to take a picture at.
    at: Vec<f32>,
    /// The pad's buttons, held from one time to another.
    press: Vec<(u32, f32, f32)>,
    soft: bool,
    /// As in `play::camera::Camera`: the panel lies on its side.
    turn: f32,
    /// Bytes for the GPU in all, and what of it holds vertices.
    memory: [usize; 2],
    seconds: f32,
    /// Four samples to a pixel of the view.
    smooth: bool,
    /// Refreshes of the panel to a frame.
    pace: u32,
    out: String,
}
impl Setup {
    fn pad(&self, t: f32) -> Pad {
        let held = self.press.iter().filter(|(_, from, to)| t >= *from && t < *to);
        Pad { buttons: held.fold(0, |all, (bit, ..)| all | bit), ..Default::default() }
    }
}
/// The bits that a pad has on every console.
fn button(name: &str) -> Option<u32> {
    let names = [("right", 0x20), ("left", 0x80), ("fast", 0x800), ("cross", 0x4000)];
    names.iter().find(|(n, _)| *n == name).map(|(_, bit)| *bit)
}
fn setup(args: &[String]) -> io::Result<Setup> {
    let mut s = Setup { at: Vec::new(), press: Vec::new(), soft: false, turn: 0.0, memory: [196 << 20, 96 << 20], seconds: f32::INFINITY, smooth: true, pace: 2, out: "still".into() };
    for arg in args {
        let bad = || io::Error::other(format!("what is {arg}?"));
        let (key, value) = arg.split_once('=').ok_or_else(bad)?;
        let all: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
        let n = all.first().copied();
        match key {
            "at" => s.at = all,
            // right@2-2.5,cross@9-9.1
            "press" => {
                for one in value.split(',') {
                    let (name, when) = one.split_once('@').ok_or_else(bad)?;
                    let (from, to) = when.split_once('-').ok_or_else(bad)?;
                    s.press.push((button(name).ok_or_else(bad)?, from.parse().map_err(|_| bad())?, to.parse().map_err(|_| bad())?));
                }
            }
            "soft" => s.soft = n.ok_or_else(bad)? > 0.0,
            "turn" => s.turn = n.ok_or_else(bad)?,
            "memory" => s.memory[1] = (n.ok_or_else(bad)? as usize) << 20,
            "seconds" => s.seconds = n.ok_or_else(bad)?,
            "smooth" => s.smooth = n.ok_or_else(bad)? > 0.0,
            "pace" => s.pace = n.ok_or_else(bad)? as u32,
            "out" => s.out = value.to_string(),
            _ => return Err(bad()),
        }
    }
    Ok(s)
}

fn ms(cycles: usize) -> f32 {
    // Twelve QPUs at 300 MHz.
    cycles as f32 / 12.0 / 300e3
}
fn write(path: &str, [w, h]: [u32; 2], rgb: Vec<u8>) -> io::Result<()> {
    std::fs::write(path, [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat())
}
/// Pictures at the times that `s` has.
fn stills(dir: &str, s: &Setup, stack: &mut u64) -> io::Result<()> {
    let script = script::start(dir, stack)?;
    let (mut heap, soft, mut rig) = if s.soft {
        (Heap::plain(s.memory[0] + (64 << 20))?, Some(Soft::new(BUS_ALIAS)), None)
    } else {
        let Rig { heap, v3d, panel } = Rig::new(s.memory[0])?;
        (heap, None, Some((v3d, panel)))
    };
    let mut scene = Scene::load(dir, &mut heap, s.memory[1])?;
    let mut frame = Frame::new(&mut heap)?;
    let size = if s.turn != 0.0 { [720, 1280] } else { [1280, 720] };
    // Behind the V3D block the picture goes to the panel's own memory.
    let page = if s.soft { heap.alloc((size[0] * size[1] * 4) as usize, 4096)?.offset } else { 0 };
    let mut t = 0.0;
    script.frame(0.0, s.pad(0.0))?;
    for (n, &at) in s.at.iter().enumerate() {
        while t < at - TICK * 0.5 {
            script.frame(TICK, s.pad(t))?;
            script.rest();
            t += TICK;
        }
        let target = rig.as_ref().map_or_else(|| Target::new(BUS_ALIAS + page as u32, size), |(_, panel)| panel.target(n % 2));
        let target = Target { multisample: s.smooth, ..target };
        // The eye gets used to what it sees before the picture is taken.
        for look in 0..LOOKS {
            let built = scene.build(&heap.map, &mut frame, target, &script.app.borrow(), 0.0, s.turn)?;
            let glance: Vec<[u8; 3]> = if let Some((v3d, panel)) = &mut rig {
                for lists in &built.lists {
                    alone(v3d, *lists)?;
                }
                panel.glance(n % 2, look)
            } else {
                if let Some(soft) = &soft {
                    for lists in &built.lists {
                        soft.run(&heap.map, *lists);
                    }
                }
                let pixels = &heap.map.bytes()[page..];
                Meter::places(size.map(|n| n as usize), look).map(|[x, y]| std::array::from_fn(|k| pixels[(y * size[0] as usize + x) * 4 + k])).collect()
            };
            let number = script.app.borrow().number;
            script.app.borrow_mut().see(number, glance.into_iter());
            script.frame(0.0, s.pad(t))?;
        }
        let start = Instant::now();
        // Each picture stands alone: it waits for its own place.
        let built = scene.build(&heap.map, &mut frame, target, &script.app.borrow(), 0.0, s.turn)?;
        let made = start.elapsed().as_secs_f32() * 1e3;
        let path = format!("{}-{}.ppm", s.out, n + 1);
        let told = format!("{at:6.2} s: {} draws, {} triangles, {} of them mirrored; built in {made:.1} ms", built.draws, built.triangles, built.mirrored);
        if let Some(soft) = &soft {
            let works: Vec<Work> = built.lists.iter().map(|lists| soft.run(&heap.map, *lists)).collect();
            let (vertices, vertex_cycles, pixel_cycles) = works.iter().fold((0, 0, 0), |(a, b, c), w| (a + w.vertices, b + w.vertex_cycles, c + w.pixel_cycles));
            println!("{told}; {vertices} vertices; QPU ms: vertices {:.1}, pixels {:.1}; {:.1} MB arena", ms(vertex_cycles), ms(pixel_cycles), frame.arena.used() as f32 / 1e6);
            let (size, rgb) = upright(&heap.map.bytes()[page..], size[0] as usize, size, s.turn);
            write(&path, size, rgb)?;
        } else if let Some((v3d, panel)) = &mut rig {
            let mut took = [0.0; 2];
            for lists in &built.lists {
                let each = alone(v3d, *lists)?;
                took = std::array::from_fn(|k| took[k] + each[k]);
            }
            let [bin, all] = took;
            println!("{told}; ms of binning {bin:.2}, in all {all:.2}");
            panel.flip(n % 2)?;
            panel.wait()?;
            let row = panel.pitch as usize / 4;
            let (size, rgb) = upright(&panel.pixels(n % 2)?, row, panel.size, s.turn);
            write(&path, size, rgb)?;
        }
    }
    let [made, read, _] = scene.report();
    println!("{made} places made, {:.1} MB read", read as f32 / 1e6);
    Ok(())
}

pub fn run(args: &[String]) -> io::Result<()> {
    let (dir, rest) = args.split_first().ok_or_else(|| io::Error::other("still <dir> [at=1,20] [press=right@2-2.5] [soft=1] [turn=1] [memory=96] [seconds=60] [smooth=0] [pace=2] [out=still]"))?;
    let (s, mut stack) = (setup(rest)?, 0u64);
    if s.at.is_empty() {
        return live::run(dir, &s, &mut stack);
    }
    stills(dir, &s, &mut stack)
}
