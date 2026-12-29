//! The scene on the panel. A game with a HUD runs a tick ahead on its own thread. This one makes a frame's lists while the
//! binner works on the frame before it and the renderer on the one before that. Another looks at what they took and says what to
//! change: `stats.rs`.
use super::{
    game::Input,
    scene::{Built, Frame, Scene},
    script::Pad,
    stats::{serve, Board, Counts, Device, Note, Order, Reply, Shown, Took, Watch},
    Playing, Setup,
};
use crate::{
    bench::{upright, Rig},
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
/// And for the first one, that waits for a slow card.
const LOADING: Duration = Duration::from_secs(90);
/// Seconds that one line of the report covers.
const PART: f32 = 4.0;
/// So many fingers at once show and hide the statistics.
const FINGERS: usize = 4;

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
    /// Refreshes of the panel from the picture before it.
    pace: u32,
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
/// What one line of the report says.
#[derive(Default)]
struct Part {
    frames: usize,
    late: usize,
    triangles: usize,
    sum: [f32; 5],
    most: [f32; 5],
}
impl Part {
    fn add(&mut self, took: &Took, counts: &Counts) {
        let view = took.each[counts.count.max(1) - 1];
        for (n, ms) in [took.game, took.build, took.bin, took.render() - view, view].into_iter().enumerate() {
            self.sum[n] += ms;
            self.most[n] = self.most[n].max(ms);
        }
        (self.frames, self.triangles) = (self.frames + 1, self.triangles + counts.triangles);
    }
    fn show(&self, from: f32, seconds: f32) {
        let n = self.frames.max(1);
        let [game, build, bin, aside, view]: [String; 5] = std::array::from_fn(|k| format!("{:.1} ({:.1})", self.sum[k] / n as f32, self.most[k]));
        println!("{from:6.1} s: {:.1} fps, {} late; ms mean (most): game {game}, build {build}, bin {bin}, aside {aside}, view {view}; {} triangles", n as f32 / seconds, self.late, self.triangles / n);
    }
}

pub fn run(dir: &str, s: &Setup, stack: &mut u64) -> io::Result<()> {
    touch::catch_signals();
    let playing = Playing::start(dir, 1.0 / 30.0, stack)?;
    let (script, hud) = (&playing.script, playing.game.is_some());
    let mut rig = Rig::new(s.memory[0])?;
    let size = rig.panel.size;
    let turn = s.turned(size);
    let mut scene = Scene::load(dir, &mut rig.heap, s.memory[1], hud, turn)?;
    let mut frames = [Frame::new(&mut rig.heap)?, Frame::new(&mut rig.heap)?];
    let mut fingers = Fingers::open(turn);
    let picture = if turn != 0.0 { [size[1], size[0]] } else { size };
    let (aspect, refresh) = (picture[0] as f32 / picture[1] as f32, rig.panel.refresh().as_secs_f32());
    let board = Board::new(&mut rig.heap, picture, hud)?;
    let name = Device::name().unwrap_or_else(|| "VideoCore IV".into());
    let (watch, first) = Watch::new(dir, &s.trial, &name, Device { held: rig.heap.used(), refresh: 1.0 / refresh }, &playing.hands)?;
    // The levels of this player, and those of the game's own axes.
    let (mut levels, mut theirs) = (s.levels, vec![0.0f32; playing.hands.len()]);
    let apply = |levels: &mut super::Levels, theirs: &mut Vec<f32>, orders: Vec<Order>| {
        for order in orders {
            match order {
                Order::Own(hand, n) => hand(levels, n),
                Order::Game(name, n) => playing.hands.iter().zip(theirs.iter_mut()).filter(|(hand, _)| **hand == name).for_each(|(_, level)| *level = n as f32),
            }
        }
    };
    let smooth = levels.smooth;
    apply(&mut levels, &mut theirs, first);
    levels.smooth &= smooth;
    let Rig { v3d, heap, panel } = &mut rig;
    let (v3d, map) = (&*v3d, &heap.map);
    let targets: Vec<Target> = (0..panel.pages.len()).map(|n| panel.target(n)).collect();
    script.frame(0.0, Pad::default())?;
    let start = Instant::now();

    let mut last = 0;
    let done = std::thread::scope(|scope| -> io::Result<()> {
        let panel = &mut *panel;
        let (to_bin, bins) = channel::<Vec<List>>();
        let (to_render, renders) = channel::<Work>();
        let (free, freed) = channel::<Done>();
        let (binned, from_bin) = channel::<f32>();
        let (alive, pulse) = channel::<()>();
        let (note, notes) = channel::<Note>();
        let (reply, replies) = channel::<Reply>();
        let watcher = scope.spawn(move || serve(watch, board, map, picture, notes, reply));
        for slot in 0..frames.len() {
            let _ = free.send(Done { slot, took: Took::default(), number: 0.0, glance: Vec::new() });
        }
        let binner = scope.spawn(move || -> io::Result<()> {
            for lists in bins {
                v3d.clear_caches();
                let start = Instant::now();
                for list in lists {
                    v3d.wait_room(LIMIT)?;
                    let next = v3d.flushes().wrapping_add(1);
                    v3d.run(0, list.start, list.end);
                    v3d.wait_flush(next, LIMIT)?;
                }
                let _ = binned.send(start.elapsed().as_secs_f32() * 1e3);
            }
            Ok(())
        });
        // Nothing on the panel ends a program that hangs, so it ends itself.
        scope.spawn(move || {
            let mut patience = LOADING;
            loop {
                match pulse.recv_timeout(patience) {
                    Ok(()) => patience = STUCK,
                    Err(RecvTimeoutError::Disconnected) => return,
                    Err(RecvTimeoutError::Timeout) => {
                        eprintln!("no picture for {} s", patience.as_secs());
                        std::process::exit(1);
                    }
                }
            }
        });
        let renderer = scope.spawn(move || -> io::Result<()> {
            for (n, work) in renders.into_iter().enumerate() {
                let mut took = Took::default();
                for (pass, [_, list]) in work.built.lists.iter().enumerate() {
                    let start = Instant::now();
                    // The view reads the pictures that are in memory now.
                    v3d.clear_pictures();
                    let next = v3d.frames().wrapping_add(1);
                    v3d.run(1, list.start, list.end);
                    v3d.wait_frame(next, LIMIT)?;
                    took.each[pass] = start.elapsed().as_secs_f32() * 1e3;
                }
                took.bin = from_bin.recv().unwrap_or_default();
                // Its place may go now.
                drop(work.built);
                let glance = panel.glance(work.page, n);
                panel.flip_after(work.page, work.pace)?;
                took.shown = panel.shown();
                let _ = alive.send(());
                if free.send(Done { slot: work.slot, took, number: work.number, glance }).is_err() {
                    break;
                }
            }
            panel.wait()
        });
        let mut sticks = Sticks::default();
        let mut make = || -> io::Result<()> {
            let (mut clock, mut count, mut part, mut from) = (0.0f32, 0usize, Part::default(), 0.0f32);
            // What the frame in each slot has in it, with the milliseconds of the game, of its lists, and of the wait before them.
            let mut built_with = [(Counts::default(), [0.0f32; 3]); 2];
            let (mut shown, mut touches, mut lag) = (None::<Shown>, 0, 0.0f32);
            // The game's own time: a picture that took long to load skips nothing of what was asked for.
            let mut played = 0.0f32;
            while start.elapsed().as_secs_f32() < s.seconds && !touch::stopped() && !script.app.borrow().leave {
                let waiting = Instant::now();
                let Ok(Done { slot, mut took, number, glance }) = freed.recv() else { break };
                let waited = waiting.elapsed().as_secs_f32() * 1e3;
                for Reply { orders, shown: new } in replies.try_iter() {
                    apply(&mut levels, &mut theirs, orders);
                    shown = new.unwrap_or(shown);
                }
                if !glance.is_empty() {
                    script.app.borrow_mut().see(number, glance.into_iter());
                }
                // Even steps of time for even steps on the panel.
                let now = start.elapsed().as_secs_f32();
                let pace = (1.0 / (refresh * levels.rate.max(1) as f32)).round().max(1.0);
                let step = refresh * pace;
                let late = now - clock - step;
                let dt = if late.abs() < 2.5 * step { step } else { (now - clock).clamp(0.001, 0.1) };
                // Shown later than the one before it: a lag that stays is none.
                part.late += (late - lag > 0.5 * step) as usize;
                lag = late;
                clock = if dt == step { clock + step } else { now };
                played += dt;
                let mut input = Input { levels: theirs.clone(), ..s.input(played) };
                if let Some(fingers) = &mut fingers {
                    fingers.update();
                    input.down.extend(fingers.down());
                }
                if input.down.len() >= FINGERS && touches < FINGERS {
                    let _ = note.send(Note::Toggle);
                }
                touches = input.down.len();
                // A game with a HUD has its sticks there.
                if !hud {
                    input.pad.sticks = sticks.pad(&input.down, aspect).sticks;
                }
                let building = Instant::now();
                let (over, game) = playing.step(dt, input)?;
                over.and_then(|over| scene.over(map, over));
                let page = count % targets.len();
                last = page;
                let built = scene.build(map, &mut frames[slot], targets[page], &script.app.borrow(), dt, turn, &levels, shown.as_ref())?;
                // The frame that left this place is the one that was timed.
                let (counts, before) = std::mem::replace(&mut built_with[slot], (built.counts, [game, building.elapsed().as_secs_f32() * 1e3, waited]));
                [took.game, took.build, took.wait] = before;
                if counts.count > 0 {
                    part.add(&took, &counts);
                    let _ = note.send(Note::Frame(start.elapsed().as_micros() as u64, took, counts));
                }
                count += 1;
                if now - from > PART {
                    part.show(from, now - from);
                    (part, from) = (Part::default(), now);
                }
                let number = script.app.borrow().number;
                if to_bin.send(built.lists.iter().map(|[bin, _]| *bin).collect()).is_err() || to_render.send(Work { slot, page, pace: pace as u32, built, number }).is_err() {
                    break;
                }
                script.rest();
            }
            println!("{count} frames, {:.1} fps, {:?} places made, bytes read, pictures from the next place; {levels:?}, {theirs:?}", count as f32 / start.elapsed().as_secs_f32(), scene.report());
            Ok(())
        };
        let made = make();
        drop((to_bin, to_render, note));
        binner.join().unwrap()?;
        renderer.join().unwrap()?;
        watcher.join().unwrap()?;
        made
    });
    rig.kept(done)?;
    let panel = &mut rig.panel;
    if let Some(out) = &s.out {
        let (size, rgb) = upright(&panel.pixels(last)?, panel.pitch as usize / 4, panel.size, turn);
        super::write(&format!("{out}.ppm"), size, rgb)?;
    }
    Ok(())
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
