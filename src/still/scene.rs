//! A prepared scene with the materials of ThreeRT's console/still/app, whichever it is: `<dir>` has their programs, the
//! scene and its lists, the sky, and a texture for each map that a surface has.
use crate::{
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Target, Tiles},
    mem::{Heap, Mapping},
    play::{
        camera::{length, scale, sub, Camera, Vec3},
        city::Slots,
        paint::Slot,
    },
    texture::{Sampler, Texture},
};
use std::{collections::HashMap, fs::File, io, sync::Arc};
use threert_still::{App, Bodies, Choice, Key, Moving, Place, Still, Stream};

/// Places in memory: those around the camera, and those of the frames on their way.
const PLACES: usize = 14;

/// What a number of the programs is until somebody gives it.
const NOBODY: u32 = 0x7fc0_dead;

/// Memory for the lists of one frame while the GPU works on them.
pub struct Frame {
    pub arena: Arena,
    tiles: Tiles,
}
impl Frame {
    pub fn new(heap: &mut Heap) -> io::Result<Self> {
        Ok(Self { arena: Arena::new(heap, 3 << 19)?, tiles: Tiles::new(heap, 12 << 20)? })
    }
}
/// A frame to draw. Whoever waits for the GPU lets go of `place` then.
pub struct Built {
    pub lists: [List; 2],
    pub place: Arc<Place>,
    pub draws: usize,
    pub triangles: usize,
}

/// A program, and its map.
type Dress = (usize, Option<[u32; 3]>);

pub struct Scene {
    bundle: Bundle,
    env: Env,
    unit: Slot<1>,
    offset: Slot<3>,
    clip: Slot<16>,
    map: Option<usize>,
    /// By the scene's materials: the program of each, and its map.
    materials: Vec<Dress>,
    still: Arc<Still>,
    stream: Stream,
    blocks: [Arc<Vec<crate::mem::Block>>; 2],
    boxes: Vec<(Vec3, Vec3)>,
    sky: (usize, Mesh),
    /// What moves: its models, how each mesh is drawn, and where they are for the GPU.
    bodies: Bodies,
    dressed: Vec<Dress>,
    models: u32,
    node: [Slot<4>; 4],
    moving: Vec<Moving>,
    before: Option<Vec3>,
    choice: Choice,
}
impl Scene {
    /// `memory` bytes hold vertices.
    pub fn load(dir: &str, heap: &mut Heap, memory: usize) -> io::Result<Self> {
        let read = |name: &str| std::fs::read(format!("{dir}/{name}")).map_err(|e| io::Error::other(format!("{name}: {e}")));
        let bundle = Bundle::load(&read("programs.qpu")?, heap)?;
        let still = Still::read(&read("scene.bin")?).map_err(io::Error::other)?;
        let program = |name: &str| bundle.materials.iter().position(|m| m.name == name).ok_or_else(|| io::Error::other(format!("no program {name}")));
        // What moves: for a scene without that the file has no models.
        let bytes = read("bodies.bin")?;
        let (bodies, data) = Bodies::read(&bytes).map_err(io::Error::other)?;
        let models = if data.is_empty() { 0 } else { heap.upload(data, 16)?.bus };
        // "mapped:wall" is the program `mapped` with the map of `wall`.
        let mut known: HashMap<String, [u32; 3]> = HashMap::new();
        let mut dress = |name: &str| -> io::Result<Dress> {
            let (name, key) = name.split_once(':').unwrap_or((name, ""));
            if !key.is_empty() && !known.contains_key(key) {
                let texture = Texture::from_file(&read(&format!("{key}.tex"))?).ok_or_else(|| io::Error::other(format!("{key}.tex")))?;
                let bus = heap.upload(&texture.data, 4096)?.bus;
                known.insert(key.to_string(), texture.config(bus, Sampler { bilinear: true, ..Default::default() }));
            }
            Ok((program(name)?, known.get(key).copied()))
        };
        let materials = still.materials.iter().map(|name| dress(name)).collect::<io::Result<Vec<_>>>()?;
        let dressed = bodies.meshes.iter().map(|m| dress(&m.material)).collect::<io::Result<Vec<_>>>()?;
        let sky = read("sky.bin")?;
        let word = |n: usize| u32::from_le_bytes(sky[n * 4..n * 4 + 4].try_into().unwrap());
        let (count, stride, corners) = (word(0), word(1), word(2));
        let (vertices, indices) = sky[12..].split_at((count * stride) as usize);
        let sky = (program("sky")?, Mesh { vertices: heap.upload(vertices, 16)?.bus, indices: heap.upload(indices, 16)?.bus, stride, count: corners, last: count - 1, ..Default::default() });

        let sets: [&[usize]; 1] = [&[0]];
        let size = still.portion().next_multiple_of(4096);
        let mut slots = |size: usize, count: usize| (0..count).map(|_| heap.alloc(size, 4096)).collect::<io::Result<Vec<_>>>().map(Arc::new);
        let indices = (still.place(&sets) * 2).next_multiple_of(4096);
        let blocks = [slots(size, (memory / size).min(still.parts.len()))?, slots(indices, PLACES)?];
        println!("{} of {} portions of {} KB fit; {} KB of triangles for a place", blocks[0].len(), still.parts.len(), size / 1024, indices / 1024);
        let files = (0..still.list_files()).map(|n| File::open(format!("{dir}/scene-lists{n}.bin"))).collect::<io::Result<_>>()?;
        let still = Arc::new(still);
        let counts = [blocks[0].len(), PLACES];
        let stream = Stream::new(still.clone(), File::open(format!("{dir}/scene0.bin"))?, files, &sets, Slots { map: heap.map.clone(), blocks: blocks.clone() }, counts)?;
        let boxes = still.bounds().iter().map(|(low, high)| (std::array::from_fn(|k| (low[k] + high[k]) * 0.5), std::array::from_fn(|k| (high[k] - low[k]) * 0.5))).collect();
        println!("{:.1} MB of GPU memory", heap.used() as f32 / 1e6);
        let mut env = Env::new(&bundle);
        env.values.fill(NOBODY);
        let node = ["node0", "node1", "node2", "node3"].map(|name| Slot::new(&bundle, name));
        node.iter().for_each(|slot| slot.put(&mut env, [0.0; 4]));
        Ok(Self {
            env, bodies, dressed, models, node, moving: Vec::new(), unit: Slot::new(&bundle, "unit"), offset: Slot::new(&bundle, "offset"), clip: Slot::new(&bundle, "clip"), map: bundle.name("map"),
            bundle, materials, still, stream, blocks, boxes, sky, before: None, choice: Choice::default(),
        })
    }
    /// The picture that the script asked for, `dt` seconds after the last one.
    pub fn build(&mut self, map: &Mapping, frame: &mut Frame, target: Target, app: &App, dt: f32, turn: f32) -> io::Result<Built> {
        let shot = &app.shot;
        let [w, h] = target.size.map(|n| n as f32);
        let cam = Camera::of(shot, if turn != 0.0 { h / w } else { w / h }, turn);
        let moved = self.before.replace(cam.eye).map(|last| sub(cam.eye, last)).filter(|d| dt > 0.0 && length(*d) < 2.0);
        let around = self.still.around(cam.eye, moved.map_or([0.0; 3], |d| scale(d, 1.0 / dt)));
        let wanted: Vec<Key> = around.iter().map(|(row, _)| (*row, 0)).collect();
        // The next place will do for a moment, but not for the first picture.
        let place = self.stream.place(&wanted, |(row, _)| {
            let at = around.iter().find(|(n, _)| *n == row).filter(|_| moved.is_some())?.1;
            Some(length(sub(at, cam.eye))).filter(|d| *d < 1.5 * self.still.square())
        })?;

        for (name, value) in app.params() {
            for (n, v) in value.iter().enumerate() {
                self.env.set(&self.bundle, &format!("{name}.{}", ["x", "y", "z", "w"][n]), *v);
            }
            self.env.set(&self.bundle, name, value[0]);
        }
        for (name, value) in ["depthA", "depthB"].into_iter().zip(cam.depths()) {
            self.env.set(&self.bundle, name, value);
        }
        frame.arena.reset();
        let mut pass = Pass::new(target, &frame.tiles);
        pass.view(&self.bundle, &mut self.env);
        let list = place.lists.first().ok_or_else(|| io::Error::other("a place without a list"))?;
        self.still.pick(list, &cam.planes(), cam.eye, &mut self.choice);
        // Near things first, and what lies under others last: the tiles' depth test spares the rest.
        let order = |d: &threert_still::Draw| d.near.sqrt() + length(sub(self.boxes[d.block as usize].0, cam.eye)) + if d.buried { 1e6 } else { 0.0 };
        self.choice.draws.sort_by(|a, b| order(a).total_cmp(&order(b)));
        let mut streams = vec![0u32; self.materials.len()];
        // The picture's first row is its top one, so what faces the camera runs the other way round. Both sides of a sheet are
        // there, a millimetre apart.
        pass.config(gpu::OPAQUE | gpu::BACK);
        for d in &self.choice.draws {
            let block = &self.still.blocks[d.block as usize];
            let Some(vertices) = place.vertices(block.part) else { continue };
            let (material, picture) = &self.materials[block.material as usize];
            let material = &self.bundle.materials[*material];
            let stream = &mut streams[block.material as usize];
            if *stream == 0 {
                if let (Some(n), Some(picture)) = (self.map, picture) {
                    self.env.textures[n] = *picture;
                }
                *stream = frame.arena.stream(&material.fs, &self.env)?;
            }
            self.unit.put(&mut self.env, [block.unit]);
            self.offset.put(&mut self.env, sub(block.origin, cam.eye));
            self.clip.put(&mut self.env, cam.matrix(block.origin, block.unit));
            // Each material has vertices of its own size, and all of a block are of one.
            let mesh = Mesh { vertices: self.blocks[0][vertices].bus + block.vertices, stride: block.stride, indices: self.blocks[1][list.slot].bus + d.first * 2, count: d.count, last: block.count - 1, ..Default::default() };
            pass.draw_with(&mut frame.arena, material, *stream, &self.env, &mesh)?;
        }
        // What moves, and once the sky is there, what lies in its shade.
        self.bodies.choose(app, cam.eye, &cam.planes(), self.still.radians, &mut self.moving);
        let aspect = if turn != 0.0 { h / w } else { w / h };
        self.moves(&mut pass, frame, app, aspect, turn, |blend| !blend)?;
        // The dome sits before the far plane, by more than the clipper's rounding.
        let mut clip = cam.matrix(cam.eye, 1.0);
        for k in 0..4 {
            clip[8 + k] = clip[12 + k] * 0.999;
        }
        self.clip.put(&mut self.env, clip);
        pass.config(gpu::FRONT | gpu::BACK | gpu::LESS_EQUAL | gpu::EARLY_Z);
        pass.draw(&mut frame.arena, &self.bundle.materials[self.sky.0], &self.env, &self.sky.1)?;
        self.moves(&mut pass, frame, app, aspect, turn, |blend| blend)?;
        // A number that nobody gives would be zero, and the picture only a little wrong.
        let missing: Vec<&str> = self.bundle.names.iter().enumerate().filter(|(n, _)| self.env.values[*n] == NOBODY && self.map != Some(*n)).map(|(_, name)| name.as_str()).collect();
        if !missing.is_empty() {
            return Err(io::Error::other(format!("the programs read {}, and nobody gives it", missing.join(", "))));
        }
        let (draws, triangles) = (pass.draws, pass.triangles);
        let lists = pass.finish(map, &mut frame.arena, &frame.tiles, 0xff00_0000)?;
        Ok(Built { lists, place, draws, triangles })
    }
    /// The meshes of what moves, those that blend or the others.
    fn moves(&mut self, pass: &mut Pass, frame: &mut Frame, app: &App, aspect: f32, turn: f32, which: impl Fn(bool) -> bool) -> io::Result<()> {
        for m in &self.moving {
            let (mesh, node, (program, picture)) = (&self.bodies.meshes[m.mesh], &app.nodes[m.node], &self.dressed[m.mesh]);
            if !which(mesh.blends) {
                continue;
            }
            pass.config(gpu::BACK | if mesh.blends { gpu::LESS_EQUAL | gpu::EARLY_Z } else { gpu::OPAQUE });
            let cam = Camera::of(&app.shot.about(node), aspect, turn);
            self.unit.put(&mut self.env, [mesh.unit]);
            self.offset.put(&mut self.env, sub(mesh.origin, cam.eye));
            self.clip.put(&mut self.env, cam.matrix(mesh.origin, mesh.unit));
            self.node.iter().zip(node.value).for_each(|(slot, value)| slot.put(&mut self.env, value));
            if let (Some(n), Some(picture)) = (self.map, picture) {
                self.env.textures[n] = *picture;
            }
            let it = Mesh { vertices: self.models + mesh.vertices, stride: mesh.stride, indices: self.models + m.indices, count: m.count, last: mesh.count - 1, ..Default::default() };
            pass.draw(&mut frame.arena, &self.bundle.materials[*program], &self.env, &it)?;
        }
        Ok(())
    }
    /// Places made so far, bytes read for them, and pictures that had to do with the place beside theirs.
    pub fn report(&self) -> [usize; 3] {
        let told = self.stream.report();
        [told.made, told.read, told.lent]
    }
}
