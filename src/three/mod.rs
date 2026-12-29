//! three.js on this device: `vc4rt three <dir>` runs the app a build left in
//! `<dir>`; `vc4rt record <dir>` runs it on the build machine and writes down
//! what the device will need.
mod compute;
pub mod js;
mod scene;
mod tables;
mod view;

use crate::{
    bench::{upright, write_ppm, Rig},
    gpu::{List, Target},
    mem::Heap,
    soft::{Soft, Work as Drawn},
    touch,
};
use js::Guest;
use std::{
    collections::BTreeSet,
    io,
    sync::mpsc::channel,
    time::{Duration, Instant},
};
use view::{Renderer, Slot};

/// `record <dir> [demos] [frames]`: runs the app without a GPU, writes the names
/// of the programs to `programs.txt` and cooks the textures.
pub fn record(args: &[String]) -> io::Result<()> {
    let dir = args.first().ok_or_else(|| io::Error::other("record <dir>"))?;
    let number = |n: usize, other: usize| args.get(n).and_then(|a| a.parse().ok()).unwrap_or(other);
    let (demos, frames) = (number(1, 1), number(2, 8));
    let guest = Guest::new(dir, true)?;
    let (mut programs, mut textures, mut hud) = (BTreeSet::new(), BTreeSet::new(), false);
    for demo in 0..demos {
        for frame in 0..frames {
            guest.shared.borrow_mut().control = Some(format!("{{\"demo\":{demo},\"simTime\":{}}}", frame as f32 * 1.7));
            hud |= guest.frame(1.0 / 30.0, &[])?.is_some();
            guest.shared.borrow().scene.needs(&mut programs, &mut textures);
        }
    }
    let names: Vec<String> = programs.iter().map(|p| p.name()).chain(hud.then(|| "hud".into())).collect();
    std::fs::write(format!("{dir}/programs.txt"), names.join("\n") + "\n")?;
    println!("{} programs, {} textures", names.len(), textures.len());
    let shared = guest.shared.borrow();
    std::thread::scope(|s| {
        for (id, usage) in textures {
            let image = shared.scene.images[id].as_ref().unwrap();
            let path = scene::Image::file(dir, image.hash, usage);
            if std::fs::exists(&path).unwrap_or(false) {
                continue;
            }
            s.spawn(move || {
                let made = image.cook(usage, true);
                println!("{path}: {:?} {:?}, {} KB", made.format, made.size, made.data.len() / 1024);
                std::fs::write(path, made.to_file()).unwrap();
            });
        }
    });
    Ok(())
}

struct Options {
    seconds: f32,
    /// Frames to run before a still.
    still: usize,
    turn: f32,
    multisample: bool,
    pace: u32,
    /// Everything else, for the app's `getControl`.
    control: Vec<(String, f32)>,
}

/// Reads one group of settings and hands the app those that are its own.
fn options(group: &[String], guest: &Guest) -> Options {
    let mut o = Options { seconds: 0.0, still: 0, turn: 1.0, multisample: true, pace: 0, control: Vec::new() };
    for arg in group {
        let (key, value) = arg.split_once('=').unwrap_or((arg, "1"));
        let v: f32 = value.parse().unwrap_or(0.0);
        match key {
            "seconds" => o.seconds = v,
            "still" => o.still = v as usize,
            "landscape" => o.turn = v,
            "msaa" => o.multisample = v > 0.0,
            "pace" => o.pace = v as u32,
            "soft" => {}
            name => o.control.push((name.into(), v)),
        }
    }
    let fields: Vec<String> = o.control.iter().map(|(k, v)| if ["bloom", "mirror", "hud", "autoRotate"].contains(&k.as_str()) { format!("\"{k}\":{}", *v > 0.0) } else { format!("\"{k}\":{v}") }).collect();
    if !fields.is_empty() {
        guest.shared.borrow_mut().control = Some(format!("{{{}}}", fields.join(",")));
    }
    o
}

/// The stills of `run` on a computer without the V3D block.
fn soft(dir: &str, args: &[String]) -> io::Result<()> {
    let mut heap = Heap::plain(200 << 20)?;
    let mut renderer = Renderer::new(dir, &mut heap)?;
    let guest = Guest::new(dir, false)?;
    let mut slot = Slot::new(&mut heap)?;
    let block = Soft::new(crate::mem::BUS_ALIAS);
    // Rows a power of two apart, as on the panel: the glow reads them as a texture.
    let page = heap.alloc(720 * 2048 * 4, 4096)?;
    for (n, group) in args.split(|a| a == "/").enumerate() {
        let o = options(group, &guest);
        let size: [u32; 2] = if o.turn != 0.0 { [720, 1280] } else { [1280, 720] };
        let row = size[0].next_power_of_two();
        let mut passes = Vec::new();
        for _ in 0..o.still {
            if let Some(change) = guest.frame(1.0 / 30.0, &[])? {
                block.forget(renderer.hud(&mut heap, change, o.turn)?);
            }
            let target = Target { multisample: o.multisample, row, ..Target::new(page.bus, size) };
            let lists = renderer.frame(&guest.shared.borrow().scene, &mut heap, &mut slot, target, o.turn)?;
            passes = lists.into_iter().map(|list| block.run(&heap.map, list)).collect::<Vec<Drawn>>();
        }
        // Twelve QPUs at 300 MHz.
        let ms: Vec<String> = passes.iter().map(|p| format!("{:.1}", (p.vertex_cycles + p.pixel_cycles) as f32 / 12.0 / 300e3)).collect();
        println!("{n}: {} draws, {} triangles; QPU {} ms", renderer.draws, renderer.triangles, ms.join(" + "));
        let ([w, h], rgb) = upright(&heap.map.bytes()[page.offset..], row as usize, size, o.turn);
        std::fs::write(format!("out/three-{n}.ppm"), [format!("P6\n{w} {h}\n255\n").into_bytes(), rgb].concat())?;
    }
    renderer.missing.iter().for_each(|name| println!("no program \"{name}\""));
    Ok(())
}

/// `three <dir> [name=value]... [/ ...]`: each group of settings is one run.
/// With `soft=1` first, `still=n` works without the V3D block.
pub fn run(args: &[String]) -> io::Result<()> {
    let (dir, args) = args.split_first().ok_or_else(|| io::Error::other("three <dir>"))?;
    if args.first().is_some_and(|a| a == "soft=1") {
        return soft(dir, args);
    }
    touch::catch_signals();
    let mut rig = Rig::new(200 << 20)?;
    let start = Instant::now();
    let mut renderer = Renderer::new(dir, &mut rig.heap)?;
    let programs = start.elapsed();
    let guest = Guest::new(dir, false)?;
    println!("programs {:.0} ms, script {:.0} ms", programs.as_secs_f32() * 1e3, (start.elapsed() - programs).as_secs_f32() * 1e3);
    let mut slots = [Slot::new(&mut rig.heap)?, Slot::new(&mut rig.heap)?, Slot::new(&mut rig.heap)?];
    for (n, group) in args.split(|a| a == "/").enumerate() {
        let o = options(group, &guest);
        if o.still > 0 {
            still(&mut rig, &mut renderer, &guest, &mut slots[0], &o, n)?;
        }
        if o.seconds > 0.0 {
            play(&mut rig, &mut renderer, &guest, &mut slots, &o)?;
        }
    }
    renderer.missing.iter().for_each(|name| println!("no program \"{name}\""));
    Ok(())
}
fn target(rig: &Rig, page: usize, o: &Options) -> Target {
    Target { multisample: o.multisample, ..rig.panel.target(page) }
}

/// Runs a few frames one at a time and saves the last one.
fn still(rig: &mut Rig, renderer: &mut Renderer, guest: &Guest, slot: &mut Slot, o: &Options, n: usize) -> io::Result<()> {
    let mut line = String::new();
    for frame in 0..o.still {
        let start = Instant::now();
        if let Some(change) = guest.frame(1.0 / 30.0, &[])? {
            renderer.hud(&mut rig.heap, change, o.turn)?;
        }
        let scripted = start.elapsed();
        let page = frame % 2;
        let t = target(rig, page, o);
        let lists = renderer.frame(&guest.shared.borrow().scene, &mut rig.heap, slot, t, o.turn)?;
        let built = start.elapsed() - scripted;
        let mut took = Vec::new();
        for list in lists {
            took.push(format!("{:.1}", rig.run(list)?[1]));
        }
        line = format!("script {:.1} ms, lists {:.1} ms ({} KB), {} draws, {} triangles; GPU {} ms; cores {:.1} ms", scripted.as_secs_f32() * 1e3, built.as_secs_f32() * 1e3, slot.arena.used() / 1024, renderer.draws, renderer.triangles, took.join(" + "), guest.shared.borrow().work[0]);
        rig.panel.flip(page)?;
        rig.panel.wait()?;
    }
    println!("{n}: {line}");
    let pixels = rig.panel.pixels((o.still - 1) % 2)?;
    write_ppm(&format!("out/three-{n}.ppm"), rig.panel.size, rig.panel.pitch, &pixels)
}

/// Plays until the time is over, a finger rests on the panel or the system ends
/// the program. The script and the lists of a frame, its binning and its
/// rendering each overlap those of the frames around it.
fn play(rig: &mut Rig, renderer: &mut Renderer, guest: &Guest, slots: &mut [Slot; 3], o: &Options) -> io::Result<()> {
    struct Work {
        slot: usize,
        page: usize,
        lists: Vec<[List; 2]>,
    }
    let targets: Vec<Target> = (0..rig.panel.pages.len()).map(|page| target(rig, page, o)).collect();
    let Rig { v3d, heap, panel } = rig;
    let v3d = &*v3d;
    let limit = Duration::from_millis(1500);
    let pace = o.pace;
    let step = panel.refresh().as_secs_f32() * pace.max(1) as f32;
    let mut fingers = touch::Fingers::open(o.turn);
    let start = Instant::now();
    let counter = std::sync::atomic::AtomicUsize::new(0);
    let late = &counter;
    std::thread::scope(|scope| {
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<(usize, f32)>();
        for slot in 0..slots.len() {
            let _ = free.send((slot, 0.0));
        }
        let binner = scope.spawn(move || -> io::Result<()> {
            for lists in bins {
                v3d.clear_caches();
                for list in lists {
                    let next = v3d.flushes().wrapping_add(1);
                    v3d.run(0, list.start, list.end);
                    v3d.wait_flush(next, limit)?;
                }
            }
            Ok(())
        });
        let renderer_thread = scope.spawn(move || -> io::Result<()> {
            let mut shown = Instant::now();
            for (count, work) in renders.into_iter().enumerate() {
                let start = Instant::now();
                for list in &work.lists {
                    v3d.clear_pictures();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list[1].start, list[1].end);
                    v3d.wait_frame(next, limit)?;
                }
                let took = start.elapsed().as_secs_f32() * 1e3;
                panel.flip_after(work.page, pace)?;
                // The first frames also load textures and geometry.
                if count > 30 && shown.elapsed().as_secs_f32() > step * 1.4 {
                    late.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                shown = Instant::now();
                if free.send((work.slot, took)).is_err() {
                    break;
                }
            }
            panel.wait()
        });
        let (mut count, mut script, mut lists, mut busy, mut worst, mut last) = (0, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut made = || -> io::Result<()> {
            while start.elapsed().as_secs_f32() < o.seconds && !touch::stopped() {
                let Ok((slot, took)) = freed.recv() else { break };
                busy += took;
                worst = worst.max(took);
                let now = start.elapsed().as_secs_f32();
                // Even steps of time for even steps on the panel.
                let passed = if pace > 0 && (now - last - step).abs() < 2.5 * step { step } else { now - last };
                last += passed;
                let begun = Instant::now();
                let down = fingers.as_mut().map(|f| { f.update(); f.down() }).unwrap_or_default();
                if fingers.as_ref().is_some_and(|f| f.held()) {
                    break;
                }
                if let Some(change) = guest.frame(passed.clamp(1e-3, 0.1), &down)? {
                    renderer.hud(heap, change, o.turn)?;
                }
                script += begun.elapsed().as_secs_f32() * 1e3;
                let begun = Instant::now();
                let page = count % targets.len();
                let ready = renderer.frame(&guest.shared.borrow().scene, heap, &mut slots[slot], targets[page], o.turn)?;
                lists += begun.elapsed().as_secs_f32() * 1e3;
                guest.shared.borrow_mut().stats = [renderer.draws as f64, renderer.triangles as f64, heap.used() as f64, took as f64];
                count += 1;
                if to_bin.send(ready.iter().map(|l| l[0]).collect()).is_err() || to_render.send(Work { slot, page, lists: ready }).is_err() {
                    break;
                }
            }
            Ok(())
        };
        let made = made();
        drop((to_bin, to_render));
        binner.join().unwrap()?;
        renderer_thread.join().unwrap()?;
        made?;
        let n = count.max(1) as f32;
        println!("{count} frames, {:.1} fps, {} late; script {:.1} ms, lists {:.1} ms, GPU {:.1} ms (at most {worst:.1}), {} triangles, {:.0} MB of GPU memory", n / start.elapsed().as_secs_f32(), late.load(std::sync::atomic::Ordering::Relaxed), script / n, lists / n, busy / n, renderer.triangles, heap.used() as f32 / 1e6);
        Ok(())
    })
}
