//! EdinburghRT's own game, `out/edinburgh/walk.js`, and its HUD, `hud.js`, in
//! QuickJS on a thread of their own: the traveller, the cars, the crowd, the
//! camera, the weather and the light (`walk/simulation.ts` of EdinburghRT), and
//! the controls (`walk/hud.tsx`). `scenes/edinburgh/walk.ts` is this side of it.
use super::ground::Ground;
use crate::{
    three::js::floats,
    ui::{Change, Down, Ui, SCREEN},
};
use rquickjs::{CatchResultExt, Function, Object, TypedArray};
use std::{
    cell::{Cell, RefCell},
    io,
    rc::Rc,
    sync::{Arc, Condvar, Mutex},
};

pub use super::state::{facts, Car, Person, State};

/// Places in the survey's metres, z up, and turns as yaw, pitch and roll.
impl State {
    /// Where the camera is.
    pub fn eye(&self) -> [f32; 3] {
        [self.camera.x, self.camera.y, self.camera.eye]
    }
    /// Where the traveller stands.
    pub fn hero(&self) -> [f32; 3] {
        [self.player.x, self.player.y, self.player.z]
    }
    pub fn touring(&self) -> bool {
        self.tour >= 0.0
    }
}
impl Car {
    pub fn at(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    pub fn turn(&self) -> [f32; 3] {
        [self.yaw, self.pitch, self.roll]
    }
}
impl Person {
    pub fn at(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

/// What a script presses, beside the fingers on the panel.
#[derive(Clone, Default, Debug)]
pub struct Input {
    /// Actions of the walk (`walk/actions.ts`) with a space between them; `mood:3`
    /// is one with a number.
    pub asked: String,
    /// Walk right and back, look right and down, each -1 to 1.
    pub sticks: [f32; 4],
    pub run: bool,
}
impl Input {
    pub fn ask(&mut self, action: &str) {
        if !self.asked.is_empty() {
            self.asked.push(' ');
        }
        self.asked += action;
    }
}

/// What a tick leaves.
pub struct Step {
    pub state: State,
    /// The HUD, if it looks different.
    pub hud: Option<Change>,
    /// Somebody pressed Exit.
    pub leave: bool,
}
pub struct Game {
    ui: Ui,
    /// What the last tick wrote.
    state: Rc<RefCell<Result<State, String>>>,
    leave: Rc<Cell<bool>>,
}
fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}
impl Game {
    /// Without `controls` nothing lies over the picture.
    pub fn new(dir: &str, ground: Arc<Ground>, controls: bool) -> io::Result<Self> {
        let [walk, hud] = ["walk.js", "hud.js"].map(|name| std::fs::read_to_string(format!("{dir}/{name}")));
        // Without the HUD's script nothing else would be there to call each frame.
        let source = walk? + "\n" + &if controls { hud? } else { "globalThis.frame = () => {};".into() };
        let pak = std::fs::read(format!("{dir}/hud.pak"))?;
        let mut ui = Ui::new(SCREEN)?;
        let (state, leave) = (Rc::new(RefCell::new(Err("the walk wrote no state".into()))), Rc::new(Cell::new(false)));
        ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> {
                let host = Object::new(ctx.clone())?;
                let floor = ground.clone();
                host.set("elevation", Function::new(ctx.clone(), move |x: f64, y: f64| floor.elevation(x as f32, y as f32) as f64)?)?;
                host.set("inside", Function::new(ctx.clone(), move |x: f64, y: f64, r: f64| ground.inside(x as f32, y as f32, r as f32))?)?;
                let to = state.clone();
                host.set(
                    "emit",
                    Function::new(ctx.clone(), move |row: TypedArray<f32>| *to.borrow_mut() = State::read(floats(&row)))?,
                )?;
                let to = leave.clone();
                host.set("leave", Function::new(ctx.clone(), move || to.set(true))?)?;
                ctx.globals().set("host", host)
            };
            run().catch(&ctx).map_err(|e| fault("the walk's host", e))
        })?;
        ui.boot("walk", &source, &pak)?;
        Ok(Self { ui, state, leave })
    }
    /// Sets a picture up: `photo` of `scenes/edinburgh/walk.ts` reads the text.
    pub fn photo(&self, text: &str) -> io::Result<()> {
        self.ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> { ctx.globals().get::<_, Function>("photo")?.call((text,)) };
            run().catch(&ctx).map_err(|e| fault("the photo", e))
        })
    }
    pub fn tick(&mut self, dt: f32, input: Input, down: &Down) -> io::Result<Step> {
        // The thumbs first. The walk has no use for the fingers beside the HUD.
        let (hud, _) = self.ui.frame(down)?;
        let [lx, ly, rx, ry] = input.sticks;
        self.ui.guest().with(|ctx| {
            let run = || -> rquickjs::Result<()> { ctx.globals().get::<_, Function>("tick")?.call((dt, input.asked, lx, ly, rx, ry, input.run)) };
            run().catch(&ctx).map_err(|e| fault("the walk", e))
        })?;
        let state = self.state.borrow().clone().map_err(|e| fault("the walk's state", e))?;
        Ok(Step { state, hud, leave: self.leave.get() })
    }
}

/// The game on its thread, a tick ahead of the picture: `next` takes the state
/// that is ready and starts the one after it.
pub struct Ahead {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
}
#[derive(Default)]
struct Shared {
    /// The step, what is pressed and touched, and milliseconds of nothing after it.
    ask: Option<(f32, Input, Down, f32)>,
    done: Option<io::Result<Step>>,
    over: bool,
    /// Milliseconds the last tick took.
    took: f32,
}
impl Ahead {
    pub fn new(dir: &str, ground: Arc<Ground>, controls: bool) -> Self {
        let first = (1.0 / 30.0, Input::default(), Down::new(), 0.0);
        let shared = Arc::new((Mutex::new(Shared { ask: Some(first), ..Default::default() }), Condvar::new()));
        let (theirs, dir) = (shared.clone(), dir.to_string());
        // QuickJS wants more stack than a thread gets by default.
        let worker = std::thread::Builder::new()
            .name("game".into())
            .stack_size(4 << 20)
            .spawn(move || {
                let (lock, bell) = &*theirs;
                let mut game = Game::new(&dir, ground, controls);
                loop {
                    let mut shared = lock.lock().unwrap();
                    while shared.ask.is_none() && !shared.over {
                        shared = bell.wait(shared).unwrap();
                    }
                    if shared.over {
                        return;
                    }
                    let (dt, input, down, idle) = shared.ask.take().unwrap();
                    drop(shared);
                    let start = std::time::Instant::now();
                    let made = match &mut game {
                        Ok(game) => game.tick(dt, input, &down),
                        Err(error) => Err(io::Error::other(error.to_string())),
                    };
                    let busy = std::time::Instant::now();
                    while busy.elapsed().as_secs_f32() * 1e3 < idle {
                        std::hint::spin_loop();
                    }
                    let mut shared = lock.lock().unwrap();
                    shared.took = start.elapsed().as_secs_f32() * 1e3;
                    shared.done = Some(made);
                    bell.notify_all();
                }
            })
            .expect("a thread");
        Self { shared, worker: Some(worker) }
    }
    /// What the last input made of the game, and milliseconds it took to make.
    /// `idle` milliseconds of nothing are done with the next.
    pub fn next(&self, dt: f32, input: Input, down: Down, idle: f32) -> io::Result<(Step, f32)> {
        let (lock, bell) = &*self.shared;
        let mut shared = lock.lock().unwrap();
        while shared.done.is_none() {
            shared = bell.wait(shared).unwrap();
        }
        let step = shared.done.take().unwrap()?;
        shared.ask = Some((dt, input, down, idle));
        bell.notify_all();
        Ok((step, shared.took))
    }
}
impl Drop for Ahead {
    fn drop(&mut self) {
        let (lock, bell) = &*self.shared;
        lock.lock().unwrap().over = true;
        bell.notify_all();
        let _ = self.worker.take().map(|w| w.join());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Needs the files the cooks write into `out/edinburgh`.
    fn game(controls: bool) -> Option<Game> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/out/edinburgh");
        let Ok(ground) = Ground::load(dir) else {
            println!("no cooked files: skipped");
            return None;
        };
        let mut game = Game::new(dir, Arc::new(ground), controls).unwrap();
        game.tick(DT, Input::default(), &Down::new()).unwrap();
        Some(game)
    }
    const DT: f32 = 1.0 / 30.0;
    #[test]
    fn the_guided_walk_moves_through_the_street() {
        let Some(mut game) = game(false) else { return };
        let mut tick = |asked: &str| {
            let step = game.tick(DT, Input { asked: asked.into(), ..Default::default() }, &Down::new()).unwrap();
            assert!(step.hud.is_none_or(|h| h.corners.is_empty()));
            step.state
        };
        let start = tick("");
        tick("tour");
        let clock = std::time::Instant::now();
        let (mut wettest, mut far) = (0.0f32, 0.0f32);
        for _ in 0..56 * 30 {
            let now = tick("");
            wettest = wettest.max(now.weather.wet);
            far = far.max((now.eye()[0] - start.eye()[0]).hypot(now.eye()[1] - start.eye()[1]));
            assert!((70.0..110.0).contains(&now.eye()[2]) && (30.0..80.0).contains(&now.camera.fov));
        }
        println!("{:.3} ms a tick", clock.elapsed().as_secs_f32() * 1e3 / (56.0 * 30.0));
        assert!(wettest > 0.99 && far > 25.0, "{wettest} {far}");
    }
    #[test]
    fn fingers_on_the_hud_walk_look_and_press() {
        let Some(mut game) = game(true) else { return };
        let mut hud = 0;
        let mut frames = |n: usize, down: &[(u32, [f32; 2])]| {
            let mut last = None;
            for _ in 0..n {
                let step = game.tick(DT, Input::default(), &down.to_vec()).unwrap();
                hud += step.hud.is_some() as usize;
                last = Some(step);
            }
            last.unwrap()
        };
        let still = frames(20, &[]).state;
        // The middles of the sticks: walk/hud.tsx.
        let (left, right) = ([75.0 / 640.0, 270.0 / 360.0], [1.0 - 75.0 / 640.0, 270.0 / 360.0]);
        let up = [left[0], left[1] - 0.1];
        let walked = frames(30, &[(7, up)]).state;
        assert!((walked.player.x - still.player.x).hypot(walked.player.y - still.player.y) > 0.5);
        let turned = frames(30, &[(7, left), (8, [right[0] + 0.06, right[1]])]).state;
        assert!((turned.camera.yaw - walked.camera.yaw).abs() > 0.3, "{} {}", walked.camera.yaw, turned.camera.yaw);
        // A finger that comes down beside the sticks moves nothing.
        let rest = frames(60, &[]).state;
        let beside = frames(30, &[(9, [0.45, 0.45])]).state;
        assert!((beside.camera.yaw - rest.camera.yaw).abs() < 0.02 && !frames(1, &[]).leave);
        // Exit is in the corner, and acts when the finger lifts.
        assert!(!frames(2, &[(10, [0.05, 0.09])]).leave);
        assert!(frames(2, &[]).leave);
        assert!(hud < 100, "a HUD at rest is drawn again {hud} times");
    }
}
