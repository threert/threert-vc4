//! A game with a HUD of its own: both are scripts of one realm (`game.js` and `hud.js` of ThreeRT's
//! console/still/app/script.ts), in QuickJS on a thread that is a tick ahead of the picture. What the game says of a
//! picture comes as a row of numbers for the compiled player, and nothing here knows what is in it (app/apart.ts).
use super::script::Pad;
use crate::mem::Mapped;
use crate::ui::{Change, Down, Ui, SCREEN};
use rquickjs::{ArrayBuffer, CatchResultExt, Ctx, Function, Object, TypedArray};
use std::{
    cell::RefCell,
    io,
    rc::Rc,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread::JoinHandle,
    time::Instant,
};

const ROW: i32 = 8;
const HANDS: i32 = 9;
const LEAVE: i32 = 255;

/// What a tick leaves.
#[derive(Default)]
pub struct Step {
    pub row: Vec<u8>,
    /// The HUD, if it looks different.
    pub hud: Option<Change>,
    /// The names of the axes that the game applies itself (`Hands` in play.ts), when it says so: at the start.
    pub hands: Vec<String>,
    /// Somebody wants to end.
    pub leave: bool,
    /// Milliseconds that it took.
    pub took: f32,
}
struct Game {
    ui: Ui,
    /// What the script has submitted.
    said: Rc<RefCell<Step>>,
    /// The level of each of its hands.
    levels: Rc<RefCell<Vec<f32>>>,
}
/// What somebody does for a tick, and the levels that the controller wants.
#[derive(Clone, Default)]
pub struct Input {
    pub pad: Pad,
    pub down: Down,
    pub levels: Vec<f32>,
}
fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}
/// `still` of app/realm.ts.
fn host<'js>(ctx: &Ctx<'js>, dir: &str, said: &Rc<RefCell<Step>>, levels: &Rc<RefCell<Vec<f32>>>) -> rquickjs::Result<()> {
    let (still, files, to, levels) = (Object::new(ctx.clone())?, dir.to_string(), said.clone(), levels.clone());
    let read = move |ctx: Ctx<'js>, name: String| Mapped::open(&format!("{files}/{name}")).ok().map(|file| ArrayBuffer::from_source(ctx, file)).transpose();
    let submit = move |channel: i32, bytes: TypedArray<'js, u8>| {
        let mut said = to.borrow_mut();
        match channel {
            // No script runs while this holds its bytes.
            ROW => said.row = unsafe { bytes.as_bytes() }.unwrap_or_default().to_vec(),
            HANDS => said.hands = String::from_utf8_lossy(unsafe { bytes.as_bytes() }.unwrap_or_default()).split('\0').filter(|n| !n.is_empty()).map(String::from).collect(),
            LEAVE => said.leave = true,
            _ => {}
        }
    };
    let receive = move |ctx: Ctx<'js>, channel: i32| {
        let levels = levels.borrow();
        (channel == HANDS && !levels.is_empty()).then(|| ArrayBuffer::new(ctx, levels.iter().flat_map(|n| n.to_ne_bytes()).collect::<Vec<u8>>())).transpose()
    };
    still.set("read", Function::new(ctx.clone(), read)?)?;
    still.set("receive", Function::new(ctx.clone(), receive)?)?;
    still.set("submit", Function::new(ctx.clone(), submit)?)?;
    ctx.globals().set("still", still)
}
impl Game {
    /// Whether the scene in `dir` has one.
    fn there(dir: &str) -> bool {
        std::fs::exists(format!("{dir}/game.js")).unwrap_or(false)
    }
    fn new(dir: &str) -> io::Result<Self> {
        let read = |name: &str| std::fs::read(format!("{dir}/{name}")).map_err(|e| fault(name, e));
        // The game first: its HUD shows what is there.
        let source = String::from_utf8([read("game.js")?, b"\n".to_vec(), read("hud.js")?].concat()).map_err(|e| fault("the game's scripts", e))?;
        let mut ui = Ui::new(SCREEN)?;
        let (said, levels) = (Rc::<RefCell<Step>>::default(), Rc::<RefCell<Vec<f32>>>::default());
        ui.guest().with(|ctx| host(&ctx, dir, &said, &levels).catch(&ctx).map_err(|e| fault("the game's host", e)))?;
        ui.boot("game", &source, &read("hud.pak")?)?;
        Ok(Self { ui, said, levels })
    }
    fn tick(&mut self, dt: f32, Input { pad, down, levels }: Input) -> io::Result<()> {
        self.levels.replace(levels);
        // The thumbs first. The game has no use for the fingers beside its HUD.
        let (hud, _) = self.ui.frame(&down)?;
        self.ui.guest().with(|ctx| {
            let [lx, ly, rx, ry] = pad.sticks;
            let run = || -> rquickjs::Result<()> { ctx.globals().get::<_, Function>("tick")?.call((dt, pad.buttons, lx, ly, rx, ry)) };
            run().catch(&ctx).map_err(|e| fault("the game", e))
        })?;
        self.said.borrow_mut().hud = hud;
        Ok(())
    }
    /// What there is to say since the last time.
    fn step(&mut self) -> Step {
        self.said.take()
    }
}

/// The game on its thread: `next` takes the tick that is ready and starts the one after it.
pub struct Ahead {
    ask: Option<SyncSender<(f32, Input)>>,
    done: Receiver<io::Result<Step>>,
    worker: Option<JoinHandle<()>>,
}
impl Ahead {
    /// For a scene that has one: what it shows before anything happened, and its first tick has begun.
    pub fn new(dir: &str, dt: f32) -> io::Result<Option<(Self, Step)>> {
        if !Game::there(dir) {
            return Ok(None);
        }
        let ((ask, asked), (to, done), dir) = (sync_channel::<(f32, Input)>(1), sync_channel(1), dir.to_string());
        let work = move || {
            let mut game = match Game::new(&dir) {
                Ok(mut game) => {
                    let _ = to.send(Ok(game.step()));
                    game
                }
                Err(error) => return to.send(Err(error)).unwrap_or(()),
            };
            for (dt, input) in asked {
                let start = Instant::now();
                let made = game.tick(dt, input).map(|()| Step { took: start.elapsed().as_secs_f32() * 1e3, ..game.step() });
                if to.send(made).is_err() {
                    return;
                }
            }
        };
        // QuickJS wants more stack than a thread gets by default.
        let worker = std::thread::Builder::new().name("game".into()).stack_size(4 << 20).spawn(work)?;
        let it = Self { ask: Some(ask), done, worker: Some(worker) };
        let first = it.take()?;
        it.start(dt, Input::default());
        Ok(Some((it, first)))
    }
    fn take(&self) -> io::Result<Step> {
        self.done.recv().unwrap_or_else(|_| Err(io::Error::other("the game's thread is gone")))
    }
    fn start(&self, dt: f32, input: Input) {
        let _ = self.ask.as_ref().map(|ask| ask.send((dt, input)));
    }
    /// What the last input made of the game.
    pub fn next(&self, dt: f32, input: Input) -> io::Result<Step> {
        let step = self.take()?;
        self.start(dt, input);
        Ok(step)
    }
}
impl Drop for Ahead {
    fn drop(&mut self) {
        self.ask = None;
        let _ = self.worker.take().map(|w| w.join());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DT: f32 = 1.0 / 30.0;
    fn number(step: &Step, n: usize) -> f64 {
        f64::from_ne_bytes(step.row[n * 8..n * 8 + 8].try_into().unwrap())
    }
    /// Needs a scene whose game has two sticks, Exit in the corner and its first row's yaw where apart.ts has it:
    /// `STILL` names its folder.
    #[test]
    fn fingers_on_the_hud_walk_look_and_press() {
        let Some(dir) = std::env::var("STILL").ok().filter(|dir| Game::there(dir)) else {
            println!("no scene with a game: skipped");
            return;
        };
        let mut game = Game::new(&dir).unwrap();
        let first = game.step();
        assert!(first.row.len() > 9 * 8 && first.hud.is_none() && !first.leave);
        // After the head there is the eye, and then where it looks.
        let (eye, yaw) = (|s: &Step| [number(s, 5), number(s, 7)], |s: &Step| number(s, 8));
        let mut hud = 0;
        let mut frames = |n: usize, down: &[(u32, [f32; 2])]| {
            let mut last = None;
            for _ in 0..n {
                game.tick(DT, Input { down: down.to_vec(), ..Default::default() }).unwrap();
                let mut step = game.step();
                hud += step.hud.is_some() as usize;
                step.leave |= last.is_some_and(|last: Step| last.leave);
                last = Some(step);
            }
            last.unwrap()
        };
        let still = frames(30, &[]);
        let (left, right) = ([75.0 / 640.0, 270.0 / 360.0], [1.0 - 75.0 / 640.0, 270.0 / 360.0]);
        let walked = frames(30, &[(7, [left[0], left[1] - 0.1])]);
        assert!((eye(&walked)[0] - eye(&still)[0]).hypot(eye(&walked)[1] - eye(&still)[1]) > 0.5, "{:?} {:?}", eye(&walked), eye(&still));
        let turned = frames(30, &[(7, left), (8, [right[0] + 0.06, right[1]])]);
        assert!((yaw(&turned) - yaw(&walked)).abs() > 0.3, "{} {}", yaw(&walked), yaw(&turned));
        // A finger that comes down beside the sticks moves nothing.
        let rest = frames(60, &[]);
        let beside = frames(30, &[(9, [0.45, 0.45])]);
        assert!((yaw(&beside) - yaw(&rest)).abs() < 0.02 && !frames(1, &[]).leave);
        // Exit acts when the finger lifts.
        assert!(!frames(2, &[(10, [0.05, 0.09])]).leave);
        assert!(frames(2, &[]).leave);
        assert!(hud > 0 && hud < 100, "a HUD at rest is drawn again {hud} times");
    }
}
