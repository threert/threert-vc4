//! The scene on the panel: this thread makes a frame's lists while the binner works on the frame before it and the
//! renderer on the one before that.
use super::{
    scene::{Built, Frame, Scene},
    script::{self, Pad},
    Setup,
};
use crate::{
    bench::Rig,
    gpu::{List, Target},
    touch::{self, Fingers},
};
use std::{
    io,
    sync::mpsc::{channel, RecvTimeoutError},
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_millis(1500);
/// Without a picture for so long, the program ends.
const STUCK: Duration = Duration::from_secs(10);
/// Seconds that one line of the report covers.
const PART: f32 = 4.0;

/// Two sticks under the fingers: where one comes down is the middle of a stick, the left one to walk and the right one to
/// look around.
#[derive(Default)]
struct Sticks(Vec<(u32, [f32; 2])>);
impl Sticks {
    /// This much of the picture's width moves a stick all the way.
    const REACH: f32 = 0.08;
    fn pad(&mut self, down: &[(u32, [f32; 2])], aspect: f32) -> Pad {
        self.0.retain(|(id, _)| down.iter().any(|(d, _)| d == id));
        let mut pad = Pad::default();
        for &(id, [x, y]) in down {
            let from = match self.0.iter().find(|(d, _)| *d == id) {
                Some((_, from)) => *from,
                None => {
                    self.0.push((id, [x, y]));
                    [x, y]
                }
            };
            let side = if from[0] < 0.5 { 0 } else { 2 };
            pad.sticks[side] = ((x - from[0]) / Self::REACH).clamp(-1.0, 1.0);
            pad.sticks[side + 1] = ((y - from[1]) / (Self::REACH * aspect)).clamp(-1.0, 1.0);
        }
        pad
    }
}

struct Work {
    slot: usize,
    page: usize,
    built: Built,
    /// By which the script knows the picture again.
    number: f32,
}
/// A picture that is done: its place for the next one, what it took, and a glance at it.
struct Done {
    slot: usize,
    took: Took,
    number: f32,
    glance: Vec<[u8; 3]>,
}
/// Milliseconds of binning, and of rendering the mirror and the view.
type Took = [f32; 3];

pub fn run(dir: &str, s: &Setup, stack: &mut u64) -> io::Result<()> {
    touch::catch_signals();
    let script = script::start(dir, stack)?;
    let mut rig = Rig::new(s.memory[0])?;
    let mut scene = Scene::load(dir, &mut rig.heap, s.memory[1])?;
    let mut frames = [Frame::new(&mut rig.heap)?, Frame::new(&mut rig.heap)?];
    let mut fingers = Fingers::open(s.turn);
    let Rig { v3d, heap, panel } = &mut rig;
    let (v3d, map) = (&*v3d, &heap.map);
    let targets: Vec<Target> = (0..panel.pages.len()).map(|n| panel.target(n)).collect();
    let (pace, step) = (s.pace, panel.refresh().as_secs_f32() * s.pace.max(1) as f32);
    let aspect = panel.size[0].max(panel.size[1]) as f32 / panel.size[0].min(panel.size[1]) as f32;
    let start = Instant::now();
    script.frame(0.0, Pad::default())?;

    std::thread::scope(|scope| {
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<Done>();
        let (binned, from_bin) = channel::<f32>();
        let (shown, pulse) = channel::<()>();
        for slot in 0..frames.len() {
            let _ = free.send(Done { slot, took: Took::default(), number: 0.0, glance: Vec::new() });
        }
        let binner = scope.spawn(move || -> io::Result<()> {
            for lists in bins {
                v3d.clear_caches();
                let start = Instant::now();
                for list in lists {
                    let next = v3d.flushes().wrapping_add(1);
                    v3d.run(0, list.start, list.end);
                    v3d.wait_flush(next, LIMIT)?;
                }
                let _ = binned.send(start.elapsed().as_secs_f32() * 1e3);
            }
            Ok(())
        });
        // Nothing on the panel ends a program that hangs, so it ends itself.
        scope.spawn(move || loop {
            match pulse.recv_timeout(STUCK) {
                Ok(()) => {}
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    eprintln!("no picture for {} s", STUCK.as_secs());
                    std::process::exit(1);
                }
            }
        });
        let renderer = scope.spawn(move || -> io::Result<()> {
            for (n, work) in renders.into_iter().enumerate() {
                let mut took = Took::default();
                let view = work.built.lists.len() - 1;
                for (pass, [_, list]) in work.built.lists.iter().enumerate() {
                    let start = Instant::now();
                    // The view reads the mirror's picture, that is in memory now.
                    v3d.clear_caches();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list.start, list.end);
                    v3d.wait_frame(next, LIMIT)?;
                    took[if pass == view { 2 } else { 1 }] = start.elapsed().as_secs_f32() * 1e3;
                }
                took[0] = from_bin.recv().unwrap_or_default();
                // Its place may go now.
                drop(work.built);
                let glance = panel.glance(work.page, n);
                panel.flip_after(work.page, pace)?;
                let _ = shown.send(());
                if free.send(Done { slot: work.slot, took, number: work.number, glance }).is_err() {
                    break;
                }
            }
            panel.wait()
        });
        let mut sticks = Sticks::default();
        let mut make = || -> io::Result<()> {
            let (mut clock, mut count) = (0.0f32, 0usize);
            // Of the report: when it began, its frames, their milliseconds, the most of them, and their triangles.
            let (mut from, mut some, mut sum, mut most, mut triangles) = (0.0f32, 0usize, [0.0f32; 4], [0.0f32; 4], 0usize);
            while start.elapsed().as_secs_f32() < s.seconds && !touch::stopped() && !script.app.borrow().leave {
                let Ok(Done { slot, took: [bin, mirror, view], number, glance }) = freed.recv() else { break };
                if !glance.is_empty() {
                    script.app.borrow_mut().see(number, glance.into_iter());
                }
                // Even steps of time for even steps on the panel.
                let now = start.elapsed().as_secs_f32();
                let even = pace > 0 && (now - clock - step).abs() < 2.5 * step;
                let dt = if even { step } else { (now - clock).clamp(0.001, 0.1) };
                clock = if even { clock + step } else { now };
                let mut pad = s.pad(clock);
                if let Some(fingers) = &mut fingers {
                    fingers.update();
                    pad.sticks = sticks.pad(&fingers.down(), aspect).sticks;
                }
                let building = Instant::now();
                script.frame(dt, pad)?;
                let page = count % targets.len();
                let built = scene.build(map, &mut frames[slot], Target { multisample: s.smooth, ..targets[page] }, &script.app.borrow(), dt, s.turn)?;
                let took = [building.elapsed().as_secs_f32() * 1e3, bin, mirror, view];
                for (k, ms) in took.into_iter().enumerate() {
                    sum[k] += ms;
                    most[k] = most[k].max(ms);
                }
                (count, some, triangles) = (count + 1, some + 1, triangles + built.triangles);
                if now - from > PART {
                    let mean = sum.map(|ms| ms / some as f32);
                    println!("{from:6.1} s: {:.1} fps; ms mean (most): build {:.1} ({:.1}), bin {:.1} ({:.1}), mirror {:.1} ({:.1}), view {:.1} ({:.1}); {} triangles", some as f32 / (now - from), mean[0], most[0], mean[1], most[1], mean[2], most[2], mean[3], most[3], triangles / some);
                    (from, some, sum, most, triangles) = (now, 0, [0.0; 4], [0.0; 4], 0);
                }
                let number = script.app.borrow().number;
                if to_bin.send(built.lists.iter().map(|[bin, _]| *bin).collect()).is_err() || to_render.send(Work { slot, page, built, number }).is_err() {
                    break;
                }
                script.rest();
            }
            println!("{count} frames, {:.1} fps, {:?} places made, bytes read, pictures from the next place", count as f32 / start.elapsed().as_secs_f32(), scene.report());
            Ok(())
        };
        let made = make();
        drop((to_bin, to_render));
        binner.join().unwrap()?;
        renderer.join().unwrap()?;
        made
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_stick_starts_under_the_finger() {
        let mut sticks = Sticks::default();
        assert_eq!(sticks.pad(&[(1, [0.2, 0.7])], 2.0).sticks, [0.0; 4]);
        let pad = sticks.pad(&[(1, [0.24, 0.62]), (2, [0.8, 0.5])], 2.0);
        assert!((pad.sticks[0] - 0.5).abs() < 1e-5 && (pad.sticks[1] + 0.5).abs() < 1e-5 && pad.sticks[2..] == [0.0; 2]);
        // It let go and came back elsewhere.
        assert_eq!(sticks.pad(&[(2, [0.9, 0.5])], 2.0).sticks[2], 1.0);
        assert_eq!(sticks.pad(&[(1, [0.4, 0.4]), (2, [0.8, 0.5])], 2.0).sticks, [0.0; 4]);
    }
}
