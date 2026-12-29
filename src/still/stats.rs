//! ThreeRT's statistics and quality controller on this player: docs/STATS.md
//! in ThreeRT. What the V3D block, the kernel and the display say of a frame
//! goes in. Levels of what the app declared come out (`quality.json`, which it
//! has for every device alike), and the panel, which goes over the picture. The
//! judgement and the policy are `threert-stats`', as on a desktop.
use crate::{
    mem::{Block, Heap, Mapping},
    texture::{self, Format, Sampler, Texture},
};
use std::{
    fs::File,
    io::{self, Write},
    sync::mpsc::{Receiver, Sender},
};
use stats::{Change, Frame, Governor, Identity, Layout, Metric, Monitor, Pass};

/// What this player can do with less of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// What moves may be so many times as far from its shape as it was cut for.
    pub coarser: f32,
    /// Four samples to a pixel of the view.
    pub smooth: bool,
    /// Wet ground shows what is above it.
    pub mirror: bool,
    /// Frames a second.
    pub rate: u32,
}
impl Default for Levels {
    fn default() -> Self {
        Self { coarser: 1.0, smooth: true, mirror: true, rate: 60 }
    }
}
type Hand = fn(&mut Levels, usize);
/// By the names that an app's axes say: `hand` in docs/PREPARE.md of ThreeRT. The game's script applies others itself, and an
/// axis that neither knows is none here.
const HANDS: [(&str, Hand); 3] = [("detail", |l, n| l.coarser = (1u32 << n) as f32), ("samples", |l, n| l.smooth = n == 0), ("mirror", |l, n| l.mirror = n == 0)];
/// What has to be applied before the next frame.
#[derive(Clone)]
pub enum Order {
    Own(Hand, usize),
    /// An axis of the game's own, and its level.
    Game(String, usize),
}
const RATE: Hand = |l, fps| l.rate = fps as u32;

/// Hundredths of the picture's height that a HUD for thumbs leaves free: between
/// its buttons along the top and its sticks at the bottom.
const FREE: [u8; 2] = [15, 65];
/// Seconds after the last change until a level counts as where the device rests.
const REST: u64 = 8_000_000;

/// How a run is watched, from the command line.
#[derive(Clone, Default)]
pub struct Trial {
    pub shown: bool,
    /// Nothing moves. Compare with it.
    pub still: bool,
    /// The highest rate, as refreshes to a frame.
    pub pace: u32,
    /// Writes the record once a second.
    pub log: Option<String>,
    /// Where the device's levels are kept from one run to the next.
    pub state: Option<String>,
}

/// One frame on its way: what each station took, in milliseconds.
#[derive(Clone, Copy, Default)]
pub struct Took {
    pub game: f32,
    pub build: f32,
    /// The thread that builds, waiting for a frame's memory.
    pub wait: f32,
    pub bin: f32,
    /// The passes in their order; the view is the last of `Counts::passes`.
    pub each: [f32; 5],
    /// When the frame before it came to the display, in µs on the display's clock.
    pub shown: u64,
}
impl Took {
    pub fn render(&self) -> f32 {
        self.each.iter().sum()
    }
}
/// What a frame has in it.
#[derive(Clone, Copy, Default)]
pub struct Counts {
    pub draws: usize,
    pub triangles: usize,
    /// Of those, in the mirror.
    pub mirrored: usize,
    /// Bytes written for the GPU.
    pub written: usize,
    /// Name, draws and size of each pass.
    pub passes: [(&'static str, usize, [u32; 2]); 5],
    pub count: usize,
}

/// The device's own files, read once a second. What is not there stays unknown.
#[derive(Default)]
pub struct Device {
    /// Of the GPU's memory, which Linux does not count.
    pub held: usize,
    pub refresh: f32,
}
impl Device {
    pub fn name() -> Option<String> {
        let name = std::fs::read_to_string("/proc/device-tree/model").ok()?;
        Some(name.trim_end_matches('\0').trim().to_string())
    }
    fn read(&self, f: &mut Frame) {
        let number = |path: &str| std::fs::read_to_string(path).ok()?.trim().parse::<f32>().ok();
        let line = |text: &str, key: &str| text.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<f32>().ok();
        f.set(Metric::Refresh, self.refresh);
        if let Some(t) = number("/sys/class/thermal/thermal_zone0/temp") {
            f.set(Metric::Temperature, t / 1000.0);
            // The firmware's word: bit 3 is its soft limit, bit 2 is throttled now.
            let bits = std::fs::read_to_string("/sys/devices/platform/soc/soc:firmware/get_throttled").ok();
            let limited = bits.and_then(|b| u32::from_str_radix(b.trim().trim_start_matches("0x"), 16).ok()).is_some_and(|b| b & 0b1100 != 0);
            let state = match t / 1000.0 {
                t if t >= 85.0 => 3.0,
                t if t >= 80.0 || limited => 2.0,
                t if t >= 70.0 => 1.0,
                _ => 0.0,
            };
            f.set(Metric::Thermal, state);
        }
        if let Some(hz) = number("/sys/kernel/debug/clk/fw-clk-v3d/clk_rate") {
            f.set(Metric::GpuClock, hz);
        }
        if let Some(kb) = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| line(&s, "VmRSS:")) {
            f.set(Metric::Memory, kb * 1024.0 + self.held as f32);
        }
        if let Some(kb) = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| line(&s, "MemAvailable:")) {
            f.set(Metric::MemoryFree, kb * 1024.0);
        }
    }
}

pub struct Watch {
    pub monitor: Monitor,
    device: Device,
    slow: Frame,
    slow_at: Option<u64>,
    shown: Option<u64>,
    log: Option<(File, u64)>,
    state: Option<String>,
    rests: Option<u64>,
    /// The axis that each hand is for, by the governor's.
    hands: Vec<Option<Hand>>,
}
impl Watch {
    /// With what the app declares in `dir`, and the orders to begin with. `theirs`: the axes that the game's script applies.
    pub fn new(dir: &str, trial: &Trial, name: &str, device: Device, theirs: &[String]) -> io::Result<(Self, Vec<Order>)> {
        let text = std::fs::read_to_string(format!("{dir}/quality.json")).unwrap_or_else(|_| r#"{"axes":[]}"#.into());
        let mut g = Governor::declare(&text).map_err(io::Error::other)?;
        let own = |hand: &str| HANDS.iter().find(|h| h.0 == hand).map(|h| h.1);
        g.axes.retain(|a| own(&a.hand).is_some() || theirs.contains(&a.name));
        let hands = g.axes.iter().map(|a| own(&a.hand)).collect();
        let most = (device.refresh / trial.pace.max(1) as f32).round() as u16;
        let skip = g.rates.iter().take_while(|&&r| r > most).count();
        g.rates.drain(..skip);
        g.rate_rank.drain(..skip.min(g.rate_rank.len()));
        if g.rates.is_empty() {
            g.rates.push(most);
        }
        if let Some(text) = trial.state.as_ref().and_then(|path| std::fs::read_to_string(path).ok()) {
            g.restore(&text);
        }
        g.enabled = !trial.still;
        let mut monitor = Monitor::new(Identity { device: name.into(), gpu: "VideoCore IV".into(), backend: "VideoCore IV · raster".into() });
        monitor.shown = trial.shown;
        monitor.governor = g;
        let log = trial.log.as_ref().map(|path| File::create(path).map(|f| (f, 0))).transpose()?;
        let watch = Self { monitor, device, slow: Frame::new(), slow_at: None, shown: None, log, state: trial.state.clone().filter(|_| !trial.still), rests: None, hands };
        let g = &watch.monitor.governor;
        let mut orders: Vec<Order> = (0..g.axes.len()).map(|axis| watch.order(Change { axis, level: g.axes[axis].level })).collect();
        orders.push(Order::Own(RATE, g.target() as usize));
        Ok((watch, orders))
    }
    fn order(&self, c: Change) -> Order {
        if c.axis == Change::RATE {
            return Order::Own(RATE, c.level);
        }
        self.hands[c.axis].map_or_else(|| Order::Game(self.monitor.governor.axes[c.axis].name.clone(), c.level), |hand| Order::Own(hand, c.level))
    }
    /// A frame that the GPU has finished, at `now` µs. What to change for the
    /// ones after it.
    pub fn frame(&mut self, now: u64, took: &Took, counts: &Counts, picture: [u32; 2]) -> io::Result<Vec<Order>> {
        let mut f = Frame::new();
        if let Some(last) = self.shown.replace(took.shown).filter(|&last| last > 0 && took.shown > last) {
            f.set(Metric::Interval, (took.shown - last) as f32 / 1e3);
        }
        // The game has a thread of its own, and so has the building of lists.
        f.set(Metric::Cpu, took.game).set(Metric::Script, took.game).set(Metric::Worker, took.build).set(Metric::Wait, took.wait);
        // The binner works on the next frame while the renderer works on this
        // one: two stages, and the slower one counts.
        f.set(Metric::Gpu, took.render()).set(Metric::Geometry, took.bin);
        f.set(Metric::Draws, counts.draws as f32).set(Metric::Triangles, counts.triangles as f32).set(Metric::Passes, counts.count as f32);
        f.set(Metric::UploadBytes, counts.written as f32).set(Metric::Pipelines, 0.0);
        let [w, h] = picture.map(|n| n as f32);
        f.set(Metric::Width, w).set(Metric::Height, h).set(Metric::RenderWidth, w).set(Metric::RenderHeight, h);
        if self.slow_at.is_none_or(|t| now - t > 1_000_000) {
            self.slow_at = Some(now);
            self.slow = Frame::new();
            self.device.read(&mut self.slow);
        }
        f.fill(&self.slow);
        let binning = Pass { name: "binning".into(), ms: took.bin, draws: counts.draws as u32, size: picture };
        let passes = counts.passes[..counts.count].iter().zip(took.each).map(|(&(name, draws, size), ms)| Pass { name: name.into(), ms, draws: draws as u32, size });
        self.monitor.passes(passes.chain([binning]));
        let changes = self.monitor.frame(now, f);
        if !changes.is_empty() {
            self.rests = Some(now + REST);
        }
        if self.rests.is_some_and(|at| now >= at) {
            self.rests = None;
            if let Some(path) = &self.state {
                std::fs::write(path, self.monitor.governor.save())?;
            }
        }
        if let Some((file, next)) = &mut self.log {
            if now >= *next {
                *next = now + 1_000_000;
                writeln!(file, "{}", self.monitor.json())?;
            }
        }
        Ok(changes.into_iter().map(|c| self.order(c)).collect())
    }
}

/// The panel in the GPU's memory: the texture's configuration, and where it goes and
/// its size, in shares of the picture.
#[derive(Clone, Copy)]
pub struct Shown {
    pub config: [u32; 3],
    pub at: [f32; 2],
    pub size: [f32; 2],
}
/// Its two pictures: one is written while frames on their way show the other.
pub struct Board {
    blocks: [Block; 2],
    free: Option<[u8; 2]>,
    room: [usize; 2],
    next: usize,
    since: usize,
}
impl Board {
    /// `hud`: the game has one of its own.
    pub fn new(heap: &mut Heap, picture: [u32; 2], hud: bool) -> io::Result<Self> {
        let (free, [w, h]) = (hud.then_some(FREE), picture.map(|n| n as usize));
        let room = [w, free.map_or(h, |[top, bottom]| h * (bottom - top) as usize / 100 + 32)];
        let size = texture::bytes(Format::Rgba8888, room);
        Ok(Self { blocks: [heap.alloc(size, 4096)?, heap.alloc(size, 4096)?], free, room, next: 0, since: usize::MAX })
    }
    /// The panel if it has a new picture, or that there is none any more.
    pub fn update(&mut self, watch: &mut Watch, map: &Mapping, picture: [u32; 2]) -> Option<Option<Shown>> {
        self.since = self.since.saturating_add(1);
        if !watch.monitor.shown {
            return Some(None);
        }
        // Until then a frame may still read what would be written.
        if self.since < 5 {
            return None;
        }
        let (image, changed) = watch.monitor.panel(picture, Layout::of(picture, self.free))?;
        if !changed {
            return None;
        }
        let size = [image.width, image.height.min(self.room[1])];
        let texture = Texture::new(Format::Rgba8888, size.map(|n| n as u32), &[image.pixels[..size[0] * size[1] * 4].to_vec()]);
        let block = &self.blocks[self.next];
        let share = |n: [usize; 2]| std::array::from_fn(|k| n[k] as f32 / picture[k] as f32);
        map.copy(block.offset, &texture.data);
        self.next ^= 1;
        self.since = 0;
        Some(Some(Shown { config: texture.config(block.bus, Sampler { wrap: [1, 1], nearest: true, ..Default::default() }), at: share(image.at), size: share(size) }))
    }
}

/// What goes from the frame loop to the watch's thread.
pub enum Note {
    Frame(u64, Took, Counts),
    /// Fingers asked for the panel, or for none.
    Toggle,
}
/// And what comes back.
#[derive(Default)]
pub struct Reply {
    pub orders: Vec<Order>,
    pub shown: Option<Option<Shown>>,
}
/// Judges and draws on a thread of its own: a panel takes longer than a frame of
/// 30 has to spare, and nothing here has to be ready with the frame.
pub fn serve(mut watch: Watch, mut board: Board, map: &Mapping, picture: [u32; 2], notes: Receiver<Note>, replies: Sender<Reply>) -> io::Result<()> {
    for note in notes {
        let orders = match note {
            Note::Frame(now, took, counts) => watch.frame(now, &took, &counts, picture)?,
            Note::Toggle => {
                watch.monitor.shown = !watch.monitor.shown;
                Vec::new()
            }
        };
        let shown = board.update(&mut watch, map, picture);
        if replies.send(Reply { orders, shown }).is_err() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const PLAN: &str = r#"{"rates": [60, 30, 20], "rateRank": [4, 12], "axes": [
        {"name": "people", "relieves": ["gpu"], "steps": ["1 px", "2 px", "4 px", "8 px"], "rank": [1, 3, 12], "hand": "detail"},
        {"name": "lens", "relieves": ["gpu"], "steps": ["film", "plain"], "rank": [2]},
        {"name": "samples", "relieves": ["gpu"], "steps": ["4 samples", "1 sample"], "rank": [7]},
        {"name": "crowd", "relieves": ["script"], "steps": ["everyone", "nobody"], "rank": [5]}]}"#;

    struct Run {
        watch: Watch,
        levels: Levels,
        game: Vec<(String, usize)>,
        dir: String,
        t: f32,
    }
    impl Run {
        fn new(name: &str, trial: Trial) -> Self {
            let dir = std::env::temp_dir().join(format!("threert-vc4-player-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("quality.json"), PLAN).unwrap();
            let dir = dir.to_str().unwrap().to_string();
            let trial = Trial { state: trial.state.map(|s| format!("{dir}/{s}")), pace: 2, ..trial };
            let (watch, first) = Watch::new(&dir, &trial, "a board", Device { refresh: 60.0, ..Default::default() }, &["crowd".into()]).unwrap();
            let mut run = Self { watch, levels: Levels::default(), game: Vec::new(), dir, t: 0.0 };
            run.apply(first);
            run
        }
        fn apply(&mut self, orders: Vec<Order>) {
            for order in orders {
                match order {
                    Order::Own(hand, n) => hand(&mut self.levels, n),
                    Order::Game(name, n) => self.game.push((name, n)),
                }
            }
        }
        /// So many seconds of a scene whose triangles cost `bin(coarser)` ms, and its game `game`.
        fn play(&mut self, seconds: f32, bin: fn(f32) -> f32, game: f32) {
            let until = self.t + seconds;
            while self.t < until {
                let took = Took { game, build: 6.0, bin: bin(self.levels.coarser), each: [0.4, 14.0, 0.0, 0.0, 0.0], shown: (self.t * 1e6) as u64 + 1, ..Default::default() };
                let counts = Counts { draws: 200, triangles: 60_000, count: 2, ..Default::default() };
                self.t += (took.bin.max(game) * 0.06).ceil().max(60.0 / self.levels.rate as f32) / 60.0;
                let orders = self.watch.frame((self.t * 1e6) as u64, &took, &counts, [1280, 720]).unwrap();
                self.apply(orders);
            }
        }
    }

    #[test]
    fn too_many_triangles_make_people_coarser_and_a_calm_brings_them_back() {
        let mut run = Run::new("calm", Trial::default());
        // An axis without a hand here is none, and the rate is what the pace allows. The game hears of its own.
        let names: Vec<&str> = run.watch.monitor.governor.axes.iter().map(|a| a.name.as_str()).collect();
        assert_eq!((names, run.levels.rate, run.levels.coarser, run.levels.smooth, run.game.clone()), (vec!["people", "samples", "crowd"], 30, 1.0, true, vec![("crowd".into(), 0)]));
        run.play(10.0, |coarser| 20.0 + 22.0 / coarser, 3.0);
        assert!(run.levels.coarser > 1.0 && run.levels.rate == 30 && run.levels.smooth, "{:?}", run.levels);
        run.play(20.0, |coarser| 10.0 + 6.0 / coarser, 3.0);
        assert_eq!((run.levels.coarser, run.levels.rate, run.game.len()), (1.0, 30, 1));
        run.play(10.0, |_| 10.0, 45.0);
        assert_eq!(run.game.get(1), Some(&("crowd".into(), 1)), "a slow script has fewer people");
    }
    #[test]
    fn a_device_starts_where_it_came_to_rest() {
        let kept = || Trial { state: Some("rests.json".into()), ..Default::default() };
        let mut run = Run::new("rest", kept());
        run.play(20.0, |coarser| 20.0 + 22.0 / coarser, 3.0);
        let next = Run::new("rest", kept());
        assert_eq!(next.levels, run.levels);
        assert!(next.levels.coarser > 1.0);
        std::fs::remove_dir_all(next.dir).unwrap();
    }
    #[test]
    fn a_run_to_compare_with_keeps_every_level() {
        let mut run = Run::new("still", Trial { still: true, ..Default::default() });
        let before = run.levels;
        run.play(10.0, |_| 60.0, 3.0);
        assert_eq!(run.levels, before);
        assert_eq!(run.watch.monitor.governor.verdict.unwrap().limit, stats::Limit::Geometry);
    }
}
