//! The JavaScript side: QuickJS runs the app's bundle, and `__v3d3d` is the
//! bridge of ThreeRT's `ConsoleRenderer` (`console/js/bridge.ts`).
use super::{
    compute::{marching_cubes, Stars},
    scene::{hash, Draw, Geometry, Image, Nodes, Scene, Sky, Usage},
};
use crate::{
    mem::Mapped,
    ui::{Change, Ui, SCREEN},
};
use rquickjs::{function::Opt, qjs, ArrayBuffer, ArrayBufferSource, CatchResultExt, Context, Ctx, Function, Object, Runtime, TypedArray, Value};
use std::{cell::RefCell, io, rc::Rc, time::Instant};

#[derive(Default)]
pub struct Shared {
    pub scene: Scene,
    stars: Stars,
    /// For `getControl`: JSON the app reads.
    pub control: Option<String>,
    /// `getStats`: draws, triangles, bytes of GPU memory, milliseconds.
    pub stats: [f64; 4],
    /// `getSpuStats`: milliseconds and corners of the last work on all cores.
    pub work: [f64; 3],
    /// Where assets are mapped, and a hash of each one's name.
    assets: Vec<(std::ops::Range<usize>, u64)>,
}
/// What the app's script runs in.
enum Realm {
    Bare(Context),
    /// PocketJS's, for an app with a HUD of components. The HUD shares its modules
    /// with the app's, so both run in one realm.
    Hud(RefCell<Ui>),
}
impl Realm {
    fn with<R>(&self, run: impl FnOnce(Ctx) -> R) -> R {
        match self {
            Self::Bare(context) => context.with(run),
            Self::Hud(ui) => ui.borrow().guest().with(run),
        }
    }
}
pub struct Guest {
    pub shared: Rc<RefCell<Shared>>,
    realm: Realm,
}
fn fault(what: &str, error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("{what}: {error}"))
}
/// The numbers of a typed array. No script runs while a function of the bridge
/// holds them.
fn items<'a, T: Copy>(array: &'a TypedArray<'_, T>) -> &'a [T] {
    let (_, items, _) = unsafe { array.as_bytes().unwrap_or(&[]).align_to::<T>() };
    items
}
pub fn floats<'a>(array: &'a TypedArray<'_, f32>) -> &'a [f32] {
    items(array)
}

impl Guest {
    /// Runs `<dir>/main.js`, and the HUD of the app if the build left one in
    /// `<dir>/hud.js` and `hud.pak`; `asset(name)` reads `<dir>/assets/<name>`.
    /// With `keep`, `__keep(name, bytes)` writes one.
    pub fn new(dir: &str, keep: bool) -> io::Result<Self> {
        let mut source = std::fs::read_to_string(format!("{dir}/main.js"))?;
        let hud = std::fs::read_to_string(format!("{dir}/hud.js")).and_then(|script| Ok((script, std::fs::read(format!("{dir}/hud.pak"))?))).ok();
        let realm = match hud {
            Some(_) => Realm::Hud(RefCell::new(Ui::new(SCREEN)?)),
            None => {
                let runtime = Runtime::new().map_err(|e| fault("QuickJS", e))?;
                Realm::Bare(Context::full(&runtime).map_err(|e| fault("QuickJS", e))?)
            }
        };
        let shared = Rc::new(RefCell::new(Shared { scene: Scene::new(), ..Default::default() }));
        realm.with(|ctx| {
            unsafe {
                let runtime = qjs::JS_GetRuntime(ctx.as_raw().as_ptr());
                qjs::JS_SetMaxStackSize(runtime, 2 << 20);
                qjs::JS_SetGCThreshold(runtime, 24 << 20);
            }
            globals(&ctx, dir, keep, hud.is_some(), &shared).catch(&ctx).map_err(|e| fault("the bridge", e))
        })?;
        match (&realm, hud) {
            (Realm::Hud(ui), Some((script, pak))) => {
                // The app first: its HUD shows what is there.
                source.push('\n');
                source.push_str(&script);
                ui.borrow_mut().boot("main", &source, &pak)?;
            }
            _ => realm.with(|ctx| ctx.eval::<Value, _>(source).catch(&ctx).map(|_| ()).map_err(|e| fault("main.js", e)))?,
        }
        Ok(Self { shared, realm })
    }
    /// A frame of the HUD, then the app's `__v3d3d.frame(seconds, touches)`: x and y of
    /// each finger that the HUD left, in 0..1 of the picture. Returns the HUD if
    /// it looks different.
    pub fn frame(&self, seconds: f32, down: &[(u32, [f32; 2])]) -> io::Result<Option<Change>> {
        let (hud, rest) = match &self.realm {
            Realm::Hud(ui) => ui.borrow_mut().frame(down)?,
            Realm::Bare(..) => (None, down.to_vec()),
        };
        let touches: Vec<f32> = rest.iter().flat_map(|(_, at)| *at).collect();
        self.realm.with(|ctx| {
            let run = || -> rquickjs::Result<()> {
                let bridge: Object = ctx.globals().get("__v3d3d")?;
                let f: Function = bridge.get("frame")?;
                f.call((seconds, TypedArray::<f32>::new(ctx.clone(), touches)?))
            };
            run().catch(&ctx).map_err(|e| fault("frame", e))?;
            while ctx.execute_pending_job() {}
            Ok(hud)
        })
    }
}

struct Asset(Mapped);
unsafe impl ArrayBufferSource for Asset {
    fn as_ptr(&self) -> *mut u8 {
        self.0.parts().0
    }
    fn len(&self) -> usize {
        self.0.parts().1
    }
}
type Numbers<'js> = TypedArray<'js, f32>;
fn globals<'js>(ctx: &Ctx<'js>, dir: &str, keep: bool, hud: bool, shared: &Rc<RefCell<Shared>>) -> rquickjs::Result<()> {
    let g = ctx.globals();
    let start = Instant::now();
    let print = |ctx: &Ctx<'js>| {
        Function::new(ctx.clone(), |args: rquickjs::function::Rest<Value>| {
            let text: Vec<String> = args.0.iter().map(|v| v.as_string().and_then(|s| s.to_string().ok()).unwrap_or_else(|| v.as_number().map_or_else(|| format!("{v:?}"), |n| n.to_string()))).collect();
            println!("js: {}", text.join(" "));
        })
    };
    let console = Object::new(ctx.clone())?;
    for name in ["log", "warn", "error", "info", "debug"] {
        console.set(name, print(ctx)?)?;
    }
    g.set("console", console)?;
    let clock = Object::new(ctx.clone())?;
    clock.set("now", Function::new(ctx.clone(), move || start.elapsed().as_secs_f64() * 1e3)?)?;
    g.set("performance", clock)?;
    let assets = format!("{dir}/assets");
    if keep {
        let assets = assets.clone();
        g.set("__keep", Function::new(ctx.clone(), move |name: String, bytes: TypedArray<'js, u8>| std::fs::write(format!("{assets}/{name}"), items(&bytes)).unwrap())?)?;
    }
    let mapped = shared.clone();
    g.set("__asset", Function::new(ctx.clone(), move |ctx: Ctx<'js>, name: String| -> rquickjs::Result<Option<TypedArray<'js, u8>>> {
        let Ok(file) = Mapped::open(&format!("{assets}/{name}")) else { return Ok(None) };
        let (at, len) = file.parts();
        let list = &mut mapped.borrow_mut().assets;
        list.retain(|(range, _)| !range.contains(&(at as usize)));
        list.push((at as usize..at as usize + len, hash(name.as_bytes())));
        TypedArray::from_arraybuffer(ArrayBuffer::from_source(ctx, Asset(file))?).map(Some)
    })?)?;

    let b = Object::new(ctx.clone())?;
    // What this host has here and now, of ThreeRT's contracts/capabilities.ts.
    b.set("capabilities", if hud { vec!["input.touch", "ui.components"] } else { vec!["input.touch"] })?;
    // Each function of the bridge borrows the shared state for its own run.
    macro_rules! set {
        ($name:literal, |$s:ident $(, $arg:ident : $ty:ty)*| $body:expr) => {{
            let shared = shared.clone();
            b.set($name, Function::new(ctx.clone(), move |$($arg: $ty),*| { let mut state = shared.borrow_mut(); let $s = &mut *state; $body })?)?;
        }};
    }
    set!("nowMs", |_s| start.elapsed().as_secs_f64() * 1e3);
    set!("createGeometry", |s, vertices: Numbers<'js>, _count: f64, indices: Value<'js>| {
        let mut geometry = Geometry::default();
        let list: Vec<u32> = if let Ok(i) = TypedArray::<u16>::from_value(indices.clone()) {
            items(&i).iter().map(|&i| i as u32).collect()
        } else if let Ok(i) = TypedArray::<u32>::from_value(indices) {
            items(&i).to_vec()
        } else {
            Vec::new()
        };
        geometry.pack(floats(&vertices), &list);
        s.scene.geometry(geometry) as f64
    });
    set!("createDynamicGeometry", |s, _most: f64| s.scene.geometry(Geometry { dynamic: true, ..Default::default() }) as f64);
    set!("updateGeometry", |s, id: f64, vertices: Numbers<'js>, count: f64| {
        let Some(Some(geometry)) = s.scene.geometries.get_mut(id as usize) else { return false };
        // Its indices stay; the first update makes it one that moves.
        let indices: Vec<u32> = geometry.indices.iter().map(|&i| i as u32).collect();
        geometry.pack(&floats(&vertices)[..count as usize * 16], &indices);
        geometry.dynamic = true;
        true
    });
    set!("disposeGeometry", |s, id: f64| if let Some(g) = s.scene.geometries.get_mut(id as usize) { *g = None });
    let graphs = format!("{dir}/nodes");
    let dir = dir.to_string();
    set!("createTexture", |s, pixels: TypedArray<'js, u8>, width: f64, height: f64, repeat: bool, linear: bool| {
        let bytes = items(&pixels);
        // An asset goes by its name and the place in it, which spares reading it.
        let at = bytes.as_ptr() as usize;
        let hash = s.assets.iter().find(|(range, _)| range.contains(&at)).map_or_else(|| hash(bytes), |(range, name)| name ^ ((at - range.start) as u64) << 32 ^ bytes.len() as u64);
        // What the build has cooked needs no copy here.
        let cooked = !keep && Usage::ALL.iter().any(|u| std::fs::exists(Image::file(&dir, hash, *u)).unwrap_or(false));
        s.scene.images.push(Some(Image { hash, size: [width as usize, height as usize], repeat, linear, bytes: if cooked { Vec::new() } else { bytes.to_vec() } }));
        (s.scene.images.len() - 1) as f64
    });
    set!("disposeTexture", |s, id: f64| if let Some(t) = s.scene.images.get_mut(id as usize) { *t = None });
    set!("beginFrame", |s, r: f64, g: f64, b: f64, a: f64| {
        let f = &mut s.scene.frame;
        f.draws.clear();
        f.instances.clear();
        f.values.clear();
        f.next = Default::default();
        f.clear = [r, g, b, a].map(|v| v as f32);
    });
    set!("setSky", |s, on: bool, values: Opt<Numbers<'js>>| {
        let values = values.0.and_then(|v| floats(&v).get(..15).and_then(|v| v.try_into().ok())).unwrap_or([0.0; 15]);
        s.scene.frame.sky = Sky { on, values };
    });
    set!("setCamera", |s, values: Numbers<'js>| s.scene.frame.camera = floats(&values).to_vec());
    set!("setLights", |s, values: Numbers<'js>| s.scene.frame.lights = floats(&values).to_vec());
    set!("setFog", |s, r: f64, g: f64, b: f64, density: f64| s.scene.frame.fog = [r, g, b, density].map(|v| v as f32));
    set!("setEnvironment", |s, id: f64| s.scene.frame.environment = id as usize);
    set!("setBloom", |s, on: bool, threshold: f64, intensity: f64| s.scene.frame.glow = (on && intensity > 0.01).then_some([threshold as f32, intensity as f32]));
    set!("setMirror", |s, on: bool, height: Opt<f64>, share: Opt<f64>, geometry: Opt<f64>, map: Opt<f64>, p: Opt<Numbers<'js>>| {
        let m = &mut s.scene.frame.mirror;
        m.on = on && p.0.is_some();
        if let (true, Some(p)) = (m.on, p.0) {
            let p = floats(&p);
            [m.height, m.share] = [height.0, share.0].map(|v| v.unwrap_or(0.0) as f32);
            m.floor = Draw { geometry: geometry.0.unwrap_or(0.0) as usize, maps: [map.0.unwrap_or(0.0) as usize, 0, 0, 0], model: p[..16].try_into().unwrap(), colour: p[16..20].try_into().unwrap(), roughness: p[20], metalness: p[21], environment: p[22], uv: p[24..28].try_into().unwrap(), ..Default::default() };
        }
    });
    set!("drawMesh", |s, geometry: f64, map: f64, p: Numbers<'js>, flags: f64, surface: Opt<f64>, glow: Opt<f64>, normal: Opt<f64>| {
        let p = floats(&p);
        let id = |v: Opt<f64>| v.0.unwrap_or(0.0) as usize;
        let mut d = Draw { geometry: geometry as usize, maps: [map as usize, id(surface), id(glow), id(normal)], model: p[..16].try_into().unwrap(), flags: flags as u32, ..Default::default() };
        d.material(&p[16..]);
        d.nodes = std::mem::take(&mut s.scene.frame.next);
        s.scene.frame.draws.push(d);
    });
    set!("drawInstanced", |s, geometry: f64, map: f64, matrices: Numbers<'js>, colours: Option<Numbers<'js>>, count: f64, p: Numbers<'js>, flags: f64| {
        let f = &mut s.scene.frame;
        let (first, count) = (f.instances.len(), count as usize);
        let colours = colours.as_ref().map(floats);
        f.instances.extend(floats(&matrices).chunks_exact(16).take(count).enumerate().map(|(n, m)| {
            let colour = colours.and_then(|c| c.get(n * 3..n * 3 + 3)).map_or([1.0; 3], |c| c.try_into().unwrap());
            (m.try_into().unwrap(), colour)
        }));
        let mut d = Draw { geometry: geometry as usize, maps: [map as usize, 0, 0, 0], flags: flags as u32, instances: [first, f.instances.len() - first], nodes: std::mem::take(&mut f.next), ..Default::default() };
        // The mesh's own place follows the material's numbers.
        let p = floats(&p);
        d.model = p.get(14..30).map_or(std::array::from_fn(|n| (n % 5 == 0) as u32 as f32), |m| m.try_into().unwrap());
        d.material(p);
        f.draws.push(d);
    });
    set!("drawUnlit", |s, geometry: f64, shape: f64, p: Numbers<'js>, flags: f64| {
        let p = floats(&p);
        // A size that follows the distance comes as its pixels at distance 1.
        let point = if p[21] > 0.0 { [0.0, p[21]] } else { [p[20], 0.0] };
        let nodes = std::mem::take(&mut s.scene.frame.next);
        s.scene.frame.draws.push(Draw { nodes, geometry: geometry as usize, model: p[..16].try_into().unwrap(), colour: p[16..20].try_into().unwrap(), point, flags: flags as u32, shape: shape as u32, ..Default::default() });
    });
    set!("setNodes", |s, digest: String, values: Numbers<'js>, textures: Numbers<'js>| {
        let f = &mut s.scene.frame;
        let (first, values) = (f.values.len(), floats(&values));
        f.values.extend(values);
        f.next = Nodes { digest: u32::from_str_radix(&digest, 16).unwrap_or(0), values: [first, values.len()], ..Default::default() };
        for (map, pair) in f.next.maps.iter_mut().zip(floats(&textures).chunks_exact(2)) {
            *map = (pair[0] as usize, pair[1] > 0.0);
        }
    });
    set!("defineNodes", |_s, digest: String, graph: String| if keep {
        std::fs::create_dir_all(&graphs).and_then(|()| std::fs::write(format!("{graphs}/{digest}.json"), graph)).unwrap();
    });
    set!("setShadow", |s, p: Opt<Numbers<'js>>| s.scene.frame.shadow = p.0.and_then(|p| floats(&p).try_into().ok()));
    set!("setSkin", |s, id: f64, joints: TypedArray<'js, u16>, weights: Numbers<'js>| if let Some(Some(g)) = s.scene.geometries.get_mut(id as usize) { g.skin(items(&joints), floats(&weights)) });
    set!("setBones", |s, id: f64, bones: Numbers<'js>, bind: Numbers<'js>| if let (Some(Some(g)), Some((bind, rest))) = (s.scene.geometries.get_mut(id as usize), floats(&bind).split_first_chunk()) {
        g.pose(floats(&bones), bind, rest.try_into().unwrap());
    });
    set!("endFrame", |s| s.scene.count += 1);
    set!("spuMarchingCubes", |s, id: f64, n: f64, half: f64, iso: f64, _time: f64, mode: f64, balls: Numbers<'js>| {
        let start = Instant::now();
        let Some(Some(g)) = s.scene.geometries.get_mut(id as usize) else { return 0.0 };
        let corners = marching_cubes(g, n as usize, half as f32, iso as f32, mode as u32, floats(&balls)) as f64;
        s.work = [start.elapsed().as_secs_f64() * 1e3, corners, s.work[2] + 1.0];
        corners
    });
    set!("spuInitParticles", |s, count: f64, inner: f64, outer: f64| {
        s.stars = Stars::new(count as usize, inner as f32, outer as f32);
        true
    });
    set!("spuStepParticles", |s, id: f64, count: f64, time: f64, curl: f64, swirl: f64| {
        let start = Instant::now();
        let Some(Some(g)) = s.scene.geometries.get_mut(id as usize) else { return 0.0 };
        let made = s.stars.step(g, count as usize, time as f32, curl as f32, swirl as f32) as f64;
        s.work = [start.elapsed().as_secs_f64() * 1e3, made, s.work[2] + 1.0];
        made
    });
    set!("getControl", |s| s.control.clone());
    set!("loadScene", |_s, _path: String| false);
    set!("unloadScene", |_s| ());
    // Objects are made outside the macro: they need the context.
    let from = shared.clone();
    b.set("getStats", Function::new(ctx.clone(), move |ctx: Ctx<'js>| -> rquickjs::Result<Object<'js>> {
        let s = from.borrow();
        let o = Object::new(ctx)?;
        let alive = |n: usize| n as f64;
        for (name, value) in [("drawCalls", s.stats[0]), ("triangles", s.stats[1]), ("points", 0.0), ("lines", 0.0), ("geometries", alive(s.scene.geometries.iter().flatten().count())), ("textures", alive(s.scene.images.iter().flatten().count())), ("vramBytes", s.stats[2]), ("tvWidth", 1280.0), ("tvHeight", 720.0), ("renderMs", s.stats[3])] {
            o.set(name, value)?;
        }
        Ok(o)
    })?)?;
    let from = shared.clone();
    b.set("getSpuStats", Function::new(ctx.clone(), move |ctx: Ctx<'js>| -> rquickjs::Result<Object<'js>> {
        let s = from.borrow();
        let o = Object::new(ctx)?;
        for (name, value) in [("activeSpus", 4.0), ("lastMs", s.work[0]), ("lastVerts", s.work[1]), ("totalDispatches", s.work[2])] {
            o.set(name, value)?;
        }
        Ok(o)
    })?)?;
    g.set("__v3d3d", b)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Needs the showcase that ThreeRT's console/vc4/tools/build.ts makes.
    #[test]
    fn a_tap_on_a_button_shows_the_next_scene() {
        let dir = std::env::var("THREERT_APP").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../ThreeRT/out/console-vc4").into());
        if !std::fs::exists(format!("{dir}/hud.pak")).unwrap_or(false) {
            println!("no showcase with a HUD in {dir}: skipped");
            return;
        }
        let guest = Guest::new(&dir, false).unwrap();
        let run = |n: usize, down: &[(u32, [f32; 2])]| {
            let changes = (0..n).filter(|_| guest.frame(1.0 / 30.0, down).unwrap().is_some()).count();
            (changes, guest.shared.borrow().scene.draws(false).count())
        };
        let (_, first) = run(5, &[]);
        assert_eq!(run(10, &[]).0, 0, "a HUD at rest is drawn again");
        // The last of four buttons along the bottom edge.
        run(2, &[(3, [0.7, 0.88])]);
        let (changes, second) = run(5, &[]);
        assert!(changes > 0 && second != first, "{changes} {first} {second}");
        // Beside the buttons nothing happens.
        run(2, &[(4, [0.9, 0.5])]);
        assert_eq!(run(5, &[]).1, second);
        // The second button stops the turning, so that only a finger moves the camera.
        run(2, &[(5, [0.43, 0.88])]);
        run(2, &[]);
        let camera = || guest.shared.borrow().scene.frame.camera.clone();
        let still = camera();
        run(3, &[]);
        assert_eq!(camera(), still);
        // A finger that came down on a button is the HUD's wherever it goes, and the
        // scene has one that came down beside them, also over a button.
        for (id, places, turns) in [(6, [[0.43, 0.88], [0.5, 0.5], [0.8, 0.4]], false), (7, [[0.8, 0.5], [0.6, 0.6], [0.43, 0.88]], true)] {
            for at in places {
                run(1, &[(id, at)]);
            }
            run(2, &[]);
            assert_eq!(camera() != still, turns, "{id}");
        }
    }
}
