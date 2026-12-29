//! A prepared scene with the materials of ThreeRT's console/still/app, whichever it is: `<dir>` has their programs, the
//! scene and its lists, the sky, and a texture for each map that a surface has.
use crate::{
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Target, Tiles},
    mem::{Block, Heap, Mapped, Mapping},
    texture::{self, Format, Sampler, Texture},
    ui::{self, Change, Overlay, SCREEN},
};
use super::{
    camera::{length, scale, sub, Camera, Vec3},
    stats::{Counts, Levels, Shown},
};
use std::{collections::HashMap, io, sync::Arc};
use threert_still::{Above, App, Bodies, Choice, Dome, Key, Look, Memory, Moving, Place, Shot, Still, Stream, ABOVE, FAR, HOURS, VIEWS};

/// Places in memory: those around the camera, and those of the frames on their way.
const PLACES: usize = 14;
/// The picture of what wet ground mirrors, for a panel that lies: smaller than the view, and nobody sees it clearly.
const MIRROR: [u32; 2] = [640, 384];
/// And the two that become what a rough film shows of it, each drawn from the one before with the program of its name.
const SOFT: [(&str, [u32; 2]); 2] = [("small", [160, 96]), ("soft", [96, 64])];

/// Where the components of a named value of the programs are.
#[derive(Clone, Copy)]
struct Slot<const N: usize>([Option<usize>; N]);
impl<const N: usize> Slot<N> {
    fn new(bundle: &Bundle, name: &str) -> Self {
        let part = |n: usize| match N {
            1 => name.to_string(),
            9 => format!("{name}.{}{}", n / 3, n % 3),
            16 => format!("{name}.{}{}", n / 4, n % 4),
            _ => format!("{name}.{}", ["x", "y", "z", "w"][n]),
        };
        Self(std::array::from_fn(|n| bundle.name(&part(n))))
    }
    fn put(&self, env: &mut Env, value: [f32; N]) {
        for (slot, v) in self.0.iter().zip(value) {
            if let Some(n) = slot {
                env.values[*n] = v.to_bits();
            }
        }
    }
}
/// The GPU's memory for what a stream reads: slots for vertices and for indices.
struct Slots {
    map: Arc<Mapping>,
    blocks: [Arc<Vec<Block>>; 2],
}
impl Memory for Slots {
    fn vertices(&mut self, slot: usize, bytes: &[u8]) {
        self.map.copy(self.blocks[0][slot].offset, bytes);
    }
    fn indices(&mut self, slot: usize, indices: &[u16]) {
        let bytes = unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), indices.len() * 2) };
        self.map.copy(self.blocks[1][slot].offset, bytes);
    }
}
/// What a number of the programs is until somebody gives it.
const NOBODY: u32 = 0x7fc0_dead;

/// Memory for the lists of one frame while the GPU works on them.
pub struct Frame {
    pub arena: Arena,
    /// Of the view, of the mirror, of the shadows from above, and of `SOFT`.
    tiles: [Tiles; 5],
}
impl Frame {
    pub fn new(heap: &mut Heap) -> io::Result<Self> {
        Ok(Self { arena: Arena::new(heap, 3 << 19)?, tiles: [Tiles::new(heap, 12 << 20)?, Tiles::new(heap, 4 << 20)?, Tiles::new(heap, 1 << 20)?, Tiles::new(heap, 1 << 17)?, Tiles::new(heap, 1 << 17)?] })
    }
}
/// A frame to draw. Whoever waits for the GPU lets go of its place then.
pub struct Built {
    /// To bin and to render, for each pass: that of the view is the last.
    pub lists: Vec<[List; 2]>,
    pub _place: Arc<Place>,
    pub counts: Counts,
}

/// How something is drawn: its program in each kind of picture, for each of `HOURS`, and its map.
struct Dress {
    programs: [[Option<usize>; HOURS.len()]; 6],
    map: Option<[u32; 3]>,
}
impl Dress {
    fn program(&self, pass: Kind, hours: usize) -> Option<usize> {
        self.programs[pass as usize][hours]
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// With ground that mirrors, and without.
    View,
    Dry,
    Mirror,
    /// What bodies keep from the ground, from above; and ground that is in that, as in `View` and in `Dry`.
    Above,
    Near,
    NearDry,
}
/// One of a frame's pictures: what it is of, and its camera.
struct Sight {
    kind: Kind,
    shot: Shot,
    aspect: f32,
    turn: f32,
}
impl Sight {
    fn of(&self, shot: &Shot) -> Camera {
        Camera::of(shot, self.aspect, self.turn)
    }
    /// The picture's first row is its top one, so what faces the camera runs the other way round. Both sides of a sheet are
    /// there, a millimetre apart. In a mirror backs count too: at house fronts with nothing behind them.
    fn sides(&self) -> u32 {
        if self.kind == Kind::Mirror { gpu::FRONT | gpu::BACK } else { gpu::BACK }
    }
}

pub struct Scene {
    bundle: Bundle,
    env: Env,
    unit: Slot<1>,
    /// The error that may show of what moves.
    radians: f32,
    offset: Slot<3>,
    clip: Slot<16>,
    map: Option<usize>,
    /// By the scene's materials: the program of each, and its map.
    materials: Vec<Dress>,
    /// What draws in place of each program into a picture with one sample to a pixel.
    one: Vec<usize>,
    still: Arc<Still>,
    stream: Stream,
    blocks: [Arc<Vec<crate::mem::Block>>; 2],
    boxes: Vec<(Vec3, Vec3)>,
    /// The programs with the sun and without, of the view and of the mirror.
    sky: ([[usize; 2]; 2], Mesh, Dome),
    /// Where the picture of the mirror goes, and its texture; for a scene where nothing gets wet there is none.
    mirror: Option<(u32, usize)>,
    /// The same for `SOFT`, with the program of each, and four corners.
    soft: Option<([(u32, usize, usize); 2], Mesh)>,
    /// The same for the shadows, for a scene where something moves.
    over: Option<(u32, usize)>,
    above: Above,
    /// What moves: its models, how each mesh is drawn, and where they are for the GPU.
    bodies: Bodies,
    dressed: Vec<Dress>,
    models: u32,
    node: [Slot<4>; 4],
    poses: Slot<4>,
    moving: Vec<Moving>,
    before: Option<Vec3>,
    choice: Choice,
    /// The HUD of its game over all of it.
    hud: Option<Overlay>,
    /// The program and the texture for that, and for the statistics.
    over_all: (usize, usize),
}
impl Scene {
    /// `memory` bytes hold vertices. `turn` as in `Setup`, for the HUD if there is one.
    pub fn load(dir: &str, heap: &mut Heap, memory: usize, hud: bool, turn: f32) -> io::Result<Self> {
        // Their pages, for some have twenty megabytes and a CM0 leaves 227 MB to all of Linux.
        let read = |name: &str| Mapped::open(&format!("{dir}/{name}")).map_err(|e| io::Error::other(format!("{name}: {e}")));
        let bundle = Bundle::load(&read("programs.qpu")?, heap)?;
        let still = Still::read(&read("scene.bin")?).map_err(io::Error::other)?;
        let program = |name: &str| bundle.materials.iter().position(|m| m.name == name).ok_or_else(|| io::Error::other(format!("no program {name}")));
        // What moves: for a scene without that the file has no models.
        let bytes = read("bodies.bin")?;
        let (bodies, data) = Bodies::read(&bytes).map_err(io::Error::other)?;
        let models = if data.is_empty() { 0 } else { heap.upload(data, 16)?.bus };
        let mut known: HashMap<String, [u32; 3]> = HashMap::new();
        let mut map = |key: &str, heap: &mut Heap| -> io::Result<[u32; 3]> {
            if let Some(map) = known.get(key) {
                return Ok(*map);
            }
            let texture = Texture::from_file(&read(&format!("{key}.tex"))?).ok_or_else(|| io::Error::other(format!("{key}.tex")))?;
            let bus = heap.upload(&texture.data, 4096)?.bus;
            let made = texture.config(bus, Sampler { bilinear: true, ..Default::default() });
            known.insert(key.to_string(), made);
            Ok(made)
        };
        let mut dress = |name: &str| -> io::Result<Dress> {
            let look = Look::of(name);
            let of = |name: Option<&str>| -> io::Result<[Option<usize>; HOURS.len()]> {
                let Some(name) = name else { return Ok([None; HOURS.len()]) };
                let whole = program(name)?;
                Ok(HOURS.map(|hours| Some(program(&format!("{name}{hours}")).unwrap_or(whole))))
            };
            let programs = [of(look.view)?, of(look.dry)?, of(look.mirrored.as_deref())?, of(look.above.as_deref())?, of(look.near[0].as_deref())?, of(look.near[1].as_deref())?];
            Ok(Dress { programs, map: look.map.map(|key| map(key, heap)).transpose()? })
        };
        let materials = still.materials.iter().map(|name| dress(name)).collect::<io::Result<Vec<_>>>()?;
        let dressed = bodies.meshes.iter().map(|m| dress(&m.material)).collect::<io::Result<Vec<_>>>()?;
        let sky = read("sky.bin")?;
        let dome = Dome::read(&sky).map_err(io::Error::other)?;
        let last = (dome.vertices.len() as u32 / dome.stride).saturating_sub(1);
        let mesh = Mesh { vertices: heap.upload(&sky[dome.vertices.clone()], 16)?.bus, indices: heap.upload(&sky[dome.indices.clone()], 16)?.bus, stride: dome.stride, count: dome.count, last, ..Default::default() };
        let heavens = |name: &str| -> io::Result<[usize; 2]> { program(name).map(|whole| [whole, program(&format!("{name}{FAR}")).unwrap_or(whole)]) };
        let sky = ([heavens("sky")?, heavens("sky.m")?], mesh, dome);

        let one = bundle.materials.iter().enumerate().map(|(n, m)| program(&format!("{}.one", m.name)).unwrap_or(n)).collect();

        // The view alone, and with what the ground mirrors.
        let sets = &VIEWS[..if still.views.len() > VIEWS[1][1] { 2 } else { 1 }];
        let mut env = Env::new(&bundle);
        env.values.fill(NOBODY);
        let wet = still.materials.iter().any(|name| Look::of(name).mirrored.is_none());
        let mirror = if wet && sets.len() > 1 {
            let bus = heap.alloc((MIRROR[0] * MIRROR[1] * 4) as usize, 4096)?.bus;
            env.textures[bundle.name("pools").ok_or_else(|| io::Error::other("wet ground without pools"))?] = map("pools", heap)?;
            Some((bus, bundle.name("mirror").ok_or_else(|| io::Error::other("wet ground without a mirror"))?))
        } else {
            None
        };
        let soft = if mirror.is_some() && bundle.name("soft").is_some() {
            let corners: Vec<u8> = [[-1i16, -1], [1, -1], [-1, 1], [1, 1]].iter().flat_map(|[x, y]| [*x, *y, 0, 0]).flat_map(i16::to_le_bytes).collect();
            let indices: Vec<u8> = [0u16, 1, 2, 2, 1, 3].iter().flat_map(|n| n.to_le_bytes()).collect();
            let mesh = Mesh { vertices: heap.upload(&corners, 16)?.bus, indices: heap.upload(&indices, 16)?.bus, stride: 8, count: 6, last: 3, ..Default::default() };
            let mut one = |(name, [w, h]): (&str, [u32; 2])| -> io::Result<_> { Ok((heap.alloc((w * h * 4) as usize, 4096)?.bus, bundle.name(name).ok_or_else(|| io::Error::other(format!("nobody reads {name}")))?, program(name)?)) };
            Some(([one(SOFT[0])?, one(SOFT[1])?], mesh))
        } else {
            None
        };
        let over = match bundle.name("over") {
            Some(n) if !bodies.meshes.is_empty() => Some((heap.alloc((ABOVE * ABOVE * 4) as usize, 4096)?.bus, n)),
            _ => None,
        };
        if let Some(n) = bundle.name("clouds") {
            env.textures[n] = map("clouds", heap)?;
        }
        let hud = hud.then(|| Overlay::new(heap, SCREEN, turn)).transpose()?;
        let over_all = (program("hud")?, bundle.name("hud").ok_or_else(|| io::Error::other("a HUD without a picture"))?);
        let size = still.portion().next_multiple_of(4096);
        let mut slots = |size: usize, count: usize| (0..count).map(|_| heap.alloc(size, 4096)).collect::<io::Result<Vec<_>>>().map(Arc::new);
        let indices = (still.place(sets) * 2).next_multiple_of(4096);
        let blocks = [slots(size, (memory / size).min(still.parts.len()))?, slots(indices, PLACES)?];
        println!("{} of {} portions of {} KB fit; {} KB of triangles for a place", blocks[0].len(), still.parts.len(), size / 1024, indices / 1024);
        let files = (0..still.list_files()).map(|n| read(&format!("scene-lists{n}.bin"))).collect::<io::Result<_>>()?;
        let still = Arc::new(still);
        let counts = [blocks[0].len(), PLACES];
        let stream = Stream::new(still.clone(), read("scene0.bin")?, files, sets, Slots { map: heap.map.clone(), blocks: blocks.clone() }, counts)?;
        let boxes = still.bounds().iter().map(|(low, high)| (std::array::from_fn(|k| (low[k] + high[k]) * 0.5), std::array::from_fn(|k| (high[k] - low[k]) * 0.5))).collect();
        println!("{:.1} MB of GPU memory", heap.used() as f32 / 1e6);
        let node = ["node0", "node1", "node2", "node3"].map(|name| Slot::new(&bundle, name));
        let poses = Slot::new(&bundle, "poses");
        node.iter().chain([&poses]).for_each(|slot| slot.put(&mut env, [0.0; 4]));
        Ok(Self {
            env, bodies, dressed, models, node, poses, moving: Vec::new(), radians: 0.0, unit: Slot::new(&bundle, "unit"), offset: Slot::new(&bundle, "offset"), clip: Slot::new(&bundle, "clip"), map: bundle.name("map"),
            bundle, one, materials, still, stream, blocks, boxes, sky, mirror, soft, over, above: Above::default(), before: None, choice: Choice::default(), hud, over_all,
        })
    }
    /// The HUD looks like this from now on. Returns what the GPU knows its picture by.
    pub fn over(&mut self, map: &Mapping, change: Change) -> Option<u32> {
        let hud = self.hud.as_mut()?;
        hud.update(map, change);
        Some(hud.texture()[0])
    }
    /// The picture that the script asked for, `dt` seconds after the last one. `shown`: the statistics.
    pub fn build(&mut self, map: &Mapping, frame: &mut Frame, target: Target, app: &App, dt: f32, turn: f32, levels: &Levels, shown: Option<&Shown>) -> io::Result<Built> {
        let target = Target { multisample: levels.smooth, ..target };
        self.radians = self.still.radians * levels.coarser;
        let shot = app.shot;
        let [w, h] = target.size.map(|n| n as f32);
        let aspect = if turn != 0.0 { h / w } else { w / h };
        let moved = self.before.replace(shot.eye).map(|last| sub(shot.eye, last)).filter(|d| dt > 0.0 && length(*d) < 2.0);
        let around = self.still.around(shot.eye, moved.map_or([0.0; 3], |d| scale(d, 1.0 / dt)));
        let mirrored = shot.mirrored().filter(|_| levels.mirror && self.mirror.is_some());
        let wanted: Vec<Key> = around.iter().map(|(row, _)| (*row, mirrored.is_some() as usize)).collect();
        // The next place will do for a moment, but not for the first picture.
        let place = self.stream.place(&wanted, |(row, _)| {
            let at = around.iter().find(|(n, _)| *n == row).filter(|_| moved.is_some())?.1;
            Some(length(sub(at, shot.eye))).filter(|d| *d < 1.5 * self.still.square())
        })?;
        // Until it is known what shows in the mirror, there is none.
        let mirrored = mirrored.filter(|_| place.lists.len() > 1);

        for (name, value) in app.params() {
            for (n, v) in value.iter().enumerate() {
                self.env.set(&self.bundle, &format!("{name}.{}", ["x", "y", "z", "w"][n]), *v);
            }
            self.env.set(&self.bundle, name, value[0]);
        }
        let sight = Sight { kind: if mirrored.is_some() { Kind::View } else { Kind::Dry }, shot, aspect, turn };
        let camera = sight.of(&shot);
        for (name, value) in ["depthA", "depthB"].into_iter().zip(camera.depths()) {
            self.env.set(&self.bundle, name, value);
        }
        // The picture may lie on its side.
        let lower = shot.lowered(camera.tan);
        let lowered = if turn != 0.0 { [-turn * lower, 0.0] } else { [0.0, lower] };
        for (name, value) in ["lowered.x", "lowered.y"].into_iter().zip(lowered) {
            self.env.set(&self.bundle, name, value);
        }
        frame.arena.reset();
        let Frame { arena, tiles } = frame;
        let (mut lists, mut counts) = (Vec::new(), Counts::default());
        let count = |counts: &mut Counts, name: &'static str, pass: &Pass, size: [u32; 2]| {
            (counts.draws, counts.triangles) = (counts.draws + pass.draws, counts.triangles + pass.triangles);
            counts.passes[counts.count] = (name, pass.draws, size);
            counts.count += 1;
        };
        if let (Some(shot), Some((bus, texture))) = (mirrored, self.mirror) {
            let size = if turn != 0.0 { [MIRROR[1], MIRROR[0]] } else { MIRROR };
            self.env.textures[texture] = texture::config(Format::Rgba8888, size, 1, bus, Sampler { wrap: [1, 1], bilinear: true, ..Default::default() });
            let mut pass = Pass::new(Target { tiled: true, ..Target::new(bus, size) }, &tiles[1]);
            self.picture(&mut pass, arena, app, &place, &Sight { kind: Kind::Mirror, shot, aspect, turn })?;
            counts.mirrored = pass.triangles;
            count(&mut counts, "mirror", &pass, MIRROR);
            lists.push(pass.finish(map, arena, &tiles[1], 0xff00_0000)?);
            if let Some((steps, corners)) = self.soft {
                for (n, ((bus, texture, program), (name, size))) in steps.into_iter().zip(SOFT).enumerate() {
                    let lying = if turn != 0.0 { [size[1], size[0]] } else { size };
                    self.pixels(lying);
                    let mut pass = Pass::new(Target { tiled: true, ..Target::new(bus, lying) }, &tiles[3 + n]);
                    pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
                    pass.draw(arena, &self.bundle.materials[program], &self.env, &corners)?;
                    self.env.textures[texture] = texture::config(Format::Rgba8888, lying, 1, bus, Sampler { wrap: [1, 1], bilinear: true, ..Default::default() });
                    count(&mut counts, name, &pass, size);
                    lists.push(pass.finish(map, arena, &tiles[3 + n], 0xff00_0000)?);
                }
            }
        }
        if let Some((bus, texture)) = self.over {
            self.above.look(app, &self.bodies, self.radians);
            self.env.textures[texture] = texture::config(Format::Rgba8888, [ABOVE; 2], 1, bus, Sampler { wrap: [1, 1], bilinear: true, ..Default::default() });
            if !self.above.marks.is_empty() {
                let mut pass = Pass::new(Target { tiled: true, ..Target::new(bus, [ABOVE; 2]) }, &tiles[2]);
                self.pixels([ABOVE; 2]);
                self.shadows(&mut pass, arena, app)?;
                count(&mut counts, "shadows", &pass, [ABOVE; 2]);
                lists.push(pass.finish(map, arena, &tiles[2], u32::MAX)?);
            }
        }
        self.pixels(target.size);
        let mut pass = Pass::new(target, &tiles[0]);
        self.picture(&mut pass, arena, app, &place, &sight)?;
        let (program, texture) = self.over_all;
        let material = &self.bundle.materials[if target.multisample { program } else { self.one[program] }];
        if let Some(hud) = &self.hud {
            self.env.textures[texture] = hud.texture();
            hud.draw(&mut pass, arena, material, &self.env)?;
        }
        if let Some(shown) = shown {
            self.env.textures[texture] = shown.config;
            ui::plate(&mut pass, arena, material, &self.env, shown.at, shown.size, turn)?;
        }
        // A number that nobody gives would be zero, and the picture only a little wrong.
        let maps = ["map", "pools", "mirror", "small", "soft", "clouds", "over", "hud"].map(|name| self.bundle.name(name));
        let missing: Vec<&str> = self.bundle.names.iter().enumerate().filter(|(n, _)| self.env.values[*n] == NOBODY && !maps.contains(&Some(*n))).map(|(_, name)| name.as_str()).collect();
        if !missing.is_empty() {
            return Err(io::Error::other(format!("the programs read {}, and nobody gives it", missing.join(", "))));
        }
        count(&mut counts, "view", &pass, if turn != 0.0 { [target.size[1], target.size[0]] } else { target.size });
        lists.push(pass.finish(map, arena, &tiles[0], 0xff00_0000)?);
        counts.written = arena.used();
        Ok(Built { lists, _place: place, counts })
    }
    /// How large a pixel is in the next picture.
    fn pixels(&mut self, size: [u32; 2]) {
        for (name, n) in ["screen.invX", "screen.invY"].into_iter().zip(size) {
            self.env.set(&self.bundle, name, 1.0 / n as f32);
        }
    }
    /// Everything that shows in the view, or in the mirror.
    fn picture(&mut self, pass: &mut Pass, arena: &mut Arena, app: &App, place: &Place, sight: &Sight) -> io::Result<()> {
        let cam = sight.of(&sight.shot);
        pass.view(&self.bundle, &mut self.env);
        let list = place.lists.get((sight.kind == Kind::Mirror) as usize).ok_or_else(|| io::Error::other("a place without a list"))?;
        self.still.pick(list, &cam.planes(), cam.eye, &mut self.choice);
        // Near things first, and last what is mostly behind them: the tiles' depth test spares that. A long thing that starts
        // near may be behind a short one there.
        let far = |d: &threert_still::Draw| { d.near.sqrt() + sub(self.boxes[d.block as usize].0, cam.eye).iter().map(|v| v * v).sum::<f32>().sqrt() };
        self.choice.draws.sort_by(|a, b| a.behind.cmp(&b.behind).then(far(a).total_cmp(&far(b))));
        // What moves is nearer than most of what is behind it, and hides that.
        self.bodies.choose(app, cam.eye, &cam.planes(), self.radians, sight.kind == Kind::Mirror, &mut self.moving);
        self.moves(pass, arena, app, sight, |blend| !blend)?;
        let (mut streams, hours) = (vec![0u32; 2 * self.materials.len()], app.hours());
        pass.config(gpu::OPAQUE | sight.sides());
        for d in &self.choice.draws {
            let block = &self.still.blocks[d.block as usize];
            let Some(vertices) = place.vertices(block.part) else { continue };
            let dress = &self.materials[block.material as usize];
            // Ground with a shadow on it has another program.
            let near = match sight.kind {
                Kind::View => Kind::Near,
                Kind::Dry => Kind::NearDry,
                other => other,
            };
            let (middle, half) = self.boxes[d.block as usize];
            let marked = near != sight.kind && dress.program(near, hours).is_some() && self.above.touches(middle, half);
            let Some(program) = dress.program(if marked { near } else { sight.kind }, hours) else { continue };
            let material = &self.bundle.materials[program];
            let stream = &mut streams[2 * block.material as usize + marked as usize];
            if *stream == 0 {
                if let (Some(n), Some(map)) = (self.map, dress.map) {
                    self.env.textures[n] = map;
                }
                *stream = arena.stream(&material.fs, &self.env)?;
            }
            self.unit.put(&mut self.env, [block.unit]);
            self.offset.put(&mut self.env, sub(block.origin, cam.eye));
            self.clip.put(&mut self.env, cam.matrix(block.origin, block.unit));
            // Each material has vertices of its own size, and all of a block are of one.
            let mesh = Mesh { vertices: self.blocks[0][vertices].bus + block.vertices, stride: block.stride, indices: self.blocks[1][list.slot].bus + d.first * 2, count: d.count, last: block.count - 1, ..Default::default() };
            pass.draw_with(arena, material, *stream, &self.env, &mesh)?;
        }
        // The dome sits before the far plane, by more than the clipper's rounding.
        let mut clip = cam.matrix(cam.eye, 1.0);
        for k in 0..4 {
            clip[8 + k] = clip[12 + k] * 0.999;
        }
        self.clip.put(&mut self.env, clip);
        pass.config(gpu::FRONT | gpu::BACK | gpu::LESS_EQUAL | gpu::EARLY_Z);
        let (programs, sky, dome) = &self.sky;
        let (towards, cosine) = app.sun().unwrap_or(([0.0; 3], -1.0));
        for (program, parts) in programs[(sight.kind == Kind::Mirror) as usize].into_iter().zip(dome.split(towards, cosine)) {
            for (first, count) in parts {
                pass.draw(arena, &self.bundle.materials[program], &self.env, &Mesh { indices: sky.indices + first * 2, count, ..*sky })?;
            }
        }
        // Once that is there, what lies in the shade of a body, and panes.
        self.moves(pass, arena, app, sight, |blend| blend)
    }
    /// What bodies keep from the ground.
    fn shadows(&mut self, pass: &mut Pass, arena: &mut Arena, app: &App) -> io::Result<()> {
        pass.view(&self.bundle, &mut self.env);
        pass.config(gpu::ALWAYS | gpu::FRONT | gpu::BACK);
        for n in 0..self.above.marks.len() {
            let m = self.above.marks[n];
            let (mesh, node) = (&self.bodies.meshes[m.mesh], &app.nodes[m.node]);
            let Some(program) = self.dressed[m.mesh].program(Kind::Above, 0) else { continue };
            self.offset.put(&mut self.env, [mesh.origin[0], mesh.origin[1] + node.high, mesh.origin[2]]);
            self.clip.put(&mut self.env, self.above.matrix(node, mesh.origin, mesh.unit));
            self.body(pass, arena, app, &m, program)?;
        }
        Ok(())
    }
    /// The meshes of what moves, those that blend or the others.
    fn moves(&mut self, pass: &mut Pass, arena: &mut Arena, app: &App, sight: &Sight, which: impl Fn(bool) -> bool) -> io::Result<()> {
        for n in 0..self.moving.len() {
            let m = self.moving[n];
            let (mesh, node, dress) = (&self.bodies.meshes[m.mesh], &app.nodes[m.node], &self.dressed[m.mesh]);
            let Some(program) = dress.program(sight.kind, 0).filter(|_| which(mesh.blends)) else { continue };
            pass.config(sight.sides() | if mesh.blends { gpu::LESS_EQUAL | gpu::EARLY_Z } else { gpu::OPAQUE });
            let cam = sight.of(&sight.shot.about(node));
            self.offset.put(&mut self.env, sub(mesh.origin, cam.eye));
            self.clip.put(&mut self.env, cam.matrix(mesh.origin, mesh.unit));
            self.body(pass, arena, app, &m, program)?;
        }
        Ok(())
    }
    /// One of them, once it is said where from.
    fn body(&mut self, pass: &mut Pass, arena: &mut Arena, app: &App, m: &Moving, program: usize) -> io::Result<()> {
        let (mesh, node) = (&self.bodies.meshes[m.mesh], &app.nodes[m.node]);
        self.unit.put(&mut self.env, [mesh.unit]);
        self.node.iter().zip(node.value).for_each(|(slot, value)| slot.put(&mut self.env, value));
        if let (Some(n), Some(map)) = (self.map, self.dressed[m.mesh].map) {
            self.env.textures[n] = map;
        }
        let pose = app.pose(node);
        self.poses.put(&mut self.env, pose.shares);
        // What bends has four poses in buffers of their own, and then what is the same in all of them.
        let mut buffers = mesh.rows(pose).into_iter().flatten().chain([mesh.vertices]).map(|at| self.models + at).zip(mesh.strides());
        let (vertices, stride) = buffers.next().unwrap_or_default();
        let mut more = [(0, 0); 4];
        more.iter_mut().zip(buffers).for_each(|(to, from)| *to = from);
        let it = Mesh { vertices, stride, more, indices: self.models + m.indices, count: m.count, last: mesh.count - 1, ..Default::default() };
        let program = if pass.target.multisample { program } else { self.one[program] };
        pass.draw(arena, &self.bundle.materials[program], &self.env, &it)
    }
    /// Places made so far, bytes read for them, and pictures that had to do with the place beside theirs.
    pub fn report(&self) -> [usize; 3] {
        let told = self.stream.report();
        [told.made, told.read, told.lent]
    }
}
