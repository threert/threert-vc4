//! Draws a `Scene` on the V3D block: its mirror image, the view, and the glow
//! of what is bright, which the next frame's view adds.
use super::scene::{self, Draw, Geometry, Image, Program, Scene, Sky, Usage, WORDS};
use crate::{
    bundle::Bundle,
    gpu::{self, Arena, Env, List, Mesh, Pass, Shape, Target, Tiles},
    mem::{Heap, Mapped},
    texture::{self, Format, Sampler, Texture},
    ui::{Change, Overlay, SCREEN},
};
use std::{collections::HashMap, io};

const MIRROR: [u32; 2] = [384, 640];
/// What is bright, and its glow.
const GLOW: [u32; 2] = [96, 160];
/// Texels of the sun's shadow map across.
const SHADOW: u32 = 1024;

type Rows = [[f32; 4]; 4];
fn rows(columns: &[f32]) -> Rows {
    std::array::from_fn(|r| std::array::from_fn(|c| columns[c * 4 + r]))
}
fn mul(a: &Rows, b: &Rows) -> Rows {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}
fn dot3(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// The matrix of normals, up to its scale, and the sign of the determinant.
fn normals(m: &Rows) -> ([[f32; 3]; 3], f32) {
    let c = |r: usize, k: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (k + 1) % 3, (k + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let cofactors: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|k| c(r, k)));
    let det: f32 = (0..3).map(|k| m[0][k] * cofactors[0][k]).sum();
    // Unit length keeps the products of the shaders in range.
    let size = cofactors.iter().flatten().map(|v| v * v).sum::<f32>().sqrt().max(1e-30) / 3f32.sqrt();
    (cofactors.map(|row| row.map(|v| v / size * det.signum())), det.signum())
}

/// The slots of the uniforms `materials.ts` names, written for every draw.
struct Slots(HashMap<&'static str, Vec<Option<usize>>>);
/// Names with the number of their components; matrices by row and column.
const VALUES: &[(&str, usize)] = &[
    ("color", 4), ("emissive", 3), ("roughness", 1), ("metalness", 1), ("envIntensity", 1), ("uvScale", 2), ("uvOffset", 2), ("camera", 3), ("exposure", 1),
    ("sunDirection", 3), ("sunColor", 3), ("point0", 4), ("point1", 4), ("point2", 4), ("pointColor0", 3), ("pointColor1", 3), ("pointColor2", 3), ("skyLight", 3), ("groundLight", 3),
    ("fogColor", 3), ("fogDensity", 1), ("floorShare", 1), ("zenith", 3), ("horizon", 3), ("ground", 3), ("skySun", 3), ("skySunColor", 3), ("rayX", 3), ("rayY", 3), ("rayZ", 3),
    ("pointPixels", 1), ("pointReach", 1), ("ahead", 3), ("threshold", 1), ("glowIntensity", 1), ("blurStep", 2), ("extractStep", 2), ("sourceScale", 2), ("depthA", 1), ("depthB", 1),
    ("facing.scale", 1), ("facing.offset", 1), ("instanceIndex", 1), ("screen.width", 1), ("screen.height", 1), ("screen.ux", 1), ("screen.uy", 1), ("screen.u", 1), ("screen.vx", 1), ("screen.vy", 1), ("screen.v", 1),
    ("shadowX", 3), ("shadowX0", 1), ("shadowY", 3), ("shadowY0", 1), ("shadowZ", 3), ("shadowZ0", 1), ("shadowOffset", 1), ("shadowTexel", 1),
];
impl Slots {
    fn new(bundle: &Bundle) -> Self {
        let mut slots: HashMap<&'static str, Vec<Option<usize>>> = VALUES
            .iter()
            .map(|&(name, size)| (name, (0..size).map(|n| bundle.name(&if size == 1 { name.to_string() } else { format!("{name}.{}", ["x", "y", "z", "w"][n]) })).collect()))
            .collect();
        for (name, height, width) in [("clip", 4, 4), ("world", 3, 4), ("normal", 3, 3), ("view", 3, 4), ("instance", 3, 4), ("instanceNormal", 3, 3), ("object", 3, 4), ("objectClip", 4, 4)] {
            slots.insert(name, (0..height * width).map(|n| bundle.name(&format!("{name}.{}{}", n / width, n % width))).collect());
        }
        Self(slots)
    }
    fn put(&self, env: &mut Env, name: &str, values: &[f32]) {
        for (slot, value) in self.0[name].iter().zip(values) {
            if let Some(n) = slot {
                env.values[*n] = value.to_bits();
            }
        }
    }
}

/// One frame's lists and the geometry that changes every frame.
pub struct Slot {
    pub arena: Arena,
    tiles: [Tiles; 3],
    /// For the shadow map; made with it.
    shadow: Option<Tiles>,
}
impl Slot {
    pub fn new(heap: &mut Heap) -> io::Result<Self> {
        Ok(Self { arena: Arena::new(heap, 5 << 20)?, tiles: [Tiles::new(heap, 4 << 20)?, Tiles::new(heap, 1 << 20)?, Tiles::new(heap, 1 << 16)?], shadow: None })
    }
}

pub struct Renderer {
    bundle: Bundle,
    env: Env,
    slots: Slots,
    /// Where the build left textures: `<hash>.<usage>.tex`.
    dir: String,
    programs: HashMap<Program, Option<usize>>,
    meshes: HashMap<usize, (u32, Vec<Mesh>)>,
    /// Geometry of this frame, by the frame it was copied in.
    moved: HashMap<usize, (usize, Mesh)>,
    maps: HashMap<(usize, Usage), [u32; 3]>,
    /// The environment where a scene has none: the last sky's, and its maps.
    sky: Option<(Sky, [u32; 3])>,
    quad: Mesh,
    mirror: u32,
    glow: [u32; 3],
    names: [Option<usize>; 9],
    /// Slots of the numbers and textures that nodes read.
    values: Vec<Option<usize>>,
    own: [Option<usize>; 8],
    /// Edges of the triangles, for wireframes.
    wires: HashMap<usize, (u32, Vec<Mesh>)>,
    shadow: Option<u32>,
    hud: Option<Overlay>,
    pub draws: usize,
    pub triangles: usize,
    pub missing: Vec<String>,
}
/// Samplers of `materials.ts`: the four maps, then these.
const SAMPLERS: [&str; 9] = ["map", "surface", "glowmap", "slopes", "environment", "mirror", "source", "glow", "shadow"];

impl Renderer {
    pub fn new(dir: &str, heap: &mut Heap) -> io::Result<Self> {
        let bundle = Bundle::load(&std::fs::read(format!("{dir}/programs.qpu"))?, heap)?;
        // A triangle over the whole target: position, texture coordinates.
        let corners = [[-1.0f32, 1.0, 0.0, 0.0, 0.0], [-1.0, -3.0, 0.0, 0.0, 2.0], [3.0, 1.0, 0.0, 2.0, 0.0]];
        let vertices: Vec<u8> = corners.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let quad = Mesh { vertices: heap.upload(&vertices, 16)?.bus, stride: 20, count: 3, last: 2, ..Default::default() };
        let mut target = |size: [u32; 2]| -> io::Result<u32> {
            let block = heap.alloc((size[0] * size[1] * 4) as usize, 4096)?;
            heap.map.copy(block.offset, &vec![0; block.size]);
            Ok(block.bus)
        };
        let (mirror, glow) = (target(MIRROR)?, [target(GLOW)?, target(GLOW)?, target(GLOW)?]);
        let env = Env::new(&bundle);
        let slots = Slots::new(&bundle);
        let names = SAMPLERS.map(|name| bundle.name(name));
        let numbers = bundle.names.iter().filter_map(|n| n.strip_prefix("node.")?.parse::<usize>().ok()).max().map_or(0, |n| n + 1);
        let values = (0..numbers).map(|n| bundle.name(&format!("node.{n}"))).collect();
        let own = std::array::from_fn(|n| bundle.name(&format!("node.map{n}")));
        let mut made = Self { values, own, wires: HashMap::new(), shadow: None, hud: None, bundle, env, slots, dir: dir.into(), programs: HashMap::new(), meshes: HashMap::new(), moved: HashMap::new(), maps: HashMap::new(), sky: None, quad, mirror, glow, names, draws: 0, triangles: 0, missing: Vec::new() };
        made.sampler(5, texture::config(Format::Rgba8888, MIRROR, 1, mirror, Sampler { wrap: [1, 1], ..Default::default() }));
        Ok(made)
    }
    /// Takes over a HUD that looks different. Returns where its picture is.
    pub fn hud(&mut self, heap: &mut Heap, change: Change, turn: f32) -> io::Result<u32> {
        if self.hud.is_none() {
            let hud = Overlay::new(heap, SCREEN, turn)?;
            self.env.texture(&self.bundle, "hud", hud.texture());
            self.hud = Some(hud);
        }
        let hud = self.hud.as_mut().unwrap();
        hud.update(&heap.map, change);
        Ok(hud.texture()[0])
    }
    fn sampler(&mut self, n: usize, config: [u32; 3]) {
        if let Some(slot) = self.names[n] {
            self.env.textures[slot] = config;
        }
    }
    fn put(&mut self, name: &str, values: &[f32]) {
        self.slots.put(&mut self.env, name, values);
    }
    fn program(&mut self, p: Program) -> Option<usize> {
        let (bundle, missing) = (&self.bundle, &mut self.missing);
        *self.programs.entry(p).or_insert_with(|| {
            let name = p.name();
            let found = bundle.materials.iter().position(|m| m.name == name);
            if found.is_none() {
                missing.push(name);
            }
            found
        })
    }
    fn map(&mut self, scene: &Scene, heap: &mut Heap, id: usize, usage: Usage) -> io::Result<[u32; 3]> {
        if let Some(&config) = self.maps.get(&(id, usage)) {
            return Ok(config);
        }
        let Some(Some(image)) = scene.images.get(id) else { return Err(io::Error::other(format!("no texture {id}"))) };
        // Straight from the file, so the bytes take no memory of this process.
        let file = Mapped::open(&Image::file(&self.dir, image.hash, usage)).ok();
        let (made, at) = match file.as_ref().and_then(|bytes| Some((Texture::head(bytes)?, &bytes[texture::HEAD..]))) {
            Some((head, data)) => (head, heap.upload(data, 4096)?),
            None => {
                let made = image.cook(usage, false);
                let at = heap.upload(&made.data, 4096)?;
                (made, at)
            }
        };
        // The environment's rows end at the poles.
        let wrap = if usage == Usage::Environment { [0, 1] } else { [!image.repeat as u32; 2] };
        let config = made.config(at.bus, Sampler { wrap, nearest: !image.linear, bilinear: usage == Usage::Normal });
        self.maps.insert((id, usage), config);
        Ok(config)
    }
    /// What shines on a scene without an environment map: the sky's gradient,
    /// with the soft boxes of a studio, so metal has something to show.
    fn studio(&mut self, sky: &Sky, heap: &mut Heap) -> io::Result<[u32; 3]> {
        if let Some((known, config)) = &self.sky {
            if known == sky {
                return Ok(*config);
            }
        }
        let size = [128u32, 64];
        let rgba = studio(sky, size);
        let map = Texture::new(Format::Rgba8888, size, &texture::mipmaps(size, &rgba));
        let at = heap.upload(&map.data, 4096)?;
        let config = map.config(at.bus, Sampler { wrap: [0, 1], ..Default::default() });
        self.sky = Some((sky.clone(), config));
        Ok(config)
    }
    /// The geometry's meshes, copied to the GPU's memory if they are not there.
    fn meshes(&mut self, scene: &Scene, heap: &mut Heap, arena: &mut Arena, id: usize) -> io::Result<Vec<Mesh>> {
        let Some(Some(g)) = scene.geometries.get(id) else { return Ok(Vec::new()) };
        if g.dynamic {
            if let Some((frame, mesh)) = self.moved.get(&id) {
                if *frame == scene.count {
                    return Ok(vec![*mesh]);
                }
            }
            let mesh = part(&g.words, &g.indices, |bytes| arena.write(bytes, 16))?;
            // The front list may read what the mirror's list has put there.
            self.moved.insert(id, (scene.count, mesh));
            return Ok(vec![mesh]);
        }
        if let Some((version, meshes)) = self.meshes.get(&id) {
            if *version == g.version {
                return Ok(meshes.clone());
            }
        }
        let mut meshes = Vec::new();
        for (words, indices) in std::iter::once((&g.words, &g.indices)).chain(g.parts.iter().map(|(w, i)| (w, i))) {
            meshes.push(part(words, indices, |bytes| heap.upload(bytes, 16).map(|b| b.bus))?);
        }
        self.meshes.insert(id, (g.version, meshes.clone()));
        Ok(meshes)
    }

    /// The geometry's meshes with an index for each end of its triangles' edges.
    fn wires(&mut self, scene: &Scene, heap: &mut Heap, arena: &mut Arena, id: usize) -> io::Result<Vec<Mesh>> {
        let mut meshes = self.meshes(scene, heap, arena, id)?;
        let Some(Some(g)) = scene.geometries.get(id) else { return Ok(meshes) };
        if let Some((version, wires)) = self.wires.get(&id) {
            if *version == g.version && !g.dynamic {
                return Ok(wires.clone());
            }
        }
        for (mesh, (words, indices)) in meshes.iter_mut().zip(std::iter::once((&g.words, &g.indices)).chain(g.parts.iter().map(|(w, i)| (w, i)))) {
            let all: Vec<u16> = if indices.is_empty() { (0..(words.len() / WORDS) as u16).collect() } else { indices.clone() };
            let edges: Vec<u8> = all.chunks_exact(3).flat_map(|t| [t[0], t[1], t[1], t[2], t[2], t[0]]).flat_map(u16::to_le_bytes).collect();
            mesh.indices = if g.dynamic { arena.write(&edges, 16)? } else { heap.upload(&edges, 16)?.bus };
            (mesh.count, mesh.shape) = (edges.len() as u32 / 2, Shape::Lines);
        }
        self.wires.insert(id, (g.version, meshes.clone()));
        Ok(meshes)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(&mut self, scene: &Scene, heap: &mut Heap, arena: &mut Arena, pass: &mut Pass, d: &Draw, program: Program, view: &Rows, flip: Option<f32>) -> io::Result<()> {
        let Some(material) = self.program(program) else { return Ok(()) };
        let Some(Some(g)) = scene.geometries.get(d.geometry) else { return Ok(()) };
        let wire = program.0 & Program::WIRE != 0;
        let mut meshes = if wire { self.wires(scene, heap, arena, d.geometry)? } else { self.meshes(scene, heap, arena, d.geometry)? };
        for (n, id, usage) in d.nodes.textures() {
            let config = self.map(scene, heap, id, usage)?;
            if let Some(slot) = self.own[n] {
                self.env.textures[slot] = config;
            }
        }
        for (slot, value) in self.values.iter().zip(&scene.frame.values[d.nodes.values[0]..][..d.nodes.values[1]]) {
            if let Some(slot) = slot {
                self.env.values[*slot] = value.to_bits();
            }
        }
        for (n, usage) in [Usage::Colour, Usage::Surface, Usage::Colour, Usage::Normal].into_iter().enumerate() {
            if d.maps[n] != 0 {
                let config = self.map(scene, heap, d.maps[n], usage)?;
                self.sampler(n, config);
            }
        }
        for mesh in meshes.iter_mut().filter(|_| !wire) {
            mesh.shape = [Shape::Triangles, Shape::Points, Shape::Lines, if d.flags & scene::LOOP != 0 { Shape::LineLoop } else { Shape::LineStrip }][d.shape as usize];
        }
        self.put("emissive", &d.emissive);
        self.put("roughness", &[d.roughness]);
        self.put("metalness", &[d.metalness]);
        self.put("envIntensity", &[d.environment]);
        // Texture coordinates are stored in the geometry's own range.
        let uv = if d.shape == 0 { d.uv } else { [1.0, 1.0, 0.0, 0.0] };
        self.put("uvScale", &[g.uv[0] * uv[0], g.uv[1] * uv[1]]);
        self.put("uvOffset", &[g.uv[2] * uv[0] + uv[2], g.uv[3] * uv[1] + uv[3]]);
        self.put("pointPixels", &[d.point[0]]);
        // Sizes are for a picture 1080 pixels high.
        self.put("pointReach", &[d.point[1] * pass.target.size[0].min(pass.target.size[1]) as f32 / 1080.0]);
        let still: [f32; 16] = std::array::from_fn(|n| (n % 5 == 0) as u32 as f32);
        let one = [(still, [1.0; 3])];
        let object = rows(&d.model);
        let all = if d.instances[1] > 0 { &scene.frame.instances[d.instances[0]..d.instances[0] + d.instances[1]] } else { &one[..] };
        // From the front, so the early depth test spares the pixels behind.
        let toward = mul(view, &object)[3];
        let mut order: Vec<(f32, usize, &([f32; 16], [f32; 3]))> = all.iter().enumerate().map(|(n, i)| (dot3(&toward, &[i.0[12], i.0[13], i.0[14], 1.0]), n, i)).collect();
        if d.flags & scene::TRANSPARENT == 0 {
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let mut object = object;
        if let Some(height) = flip {
            object[1] = object[1].map(|v| -v);
            object[1][3] += 2.0 * height;
        }
        if d.nodes.digest != 0 && d.instances[1] > 0 {
            self.put("object", object[..3].as_flattened());
            self.put("objectClip", mul(view, &object).as_flattened());
        }
        for (_, n, (model, tint)) in order {
            let instance = rows(model);
            let world = if d.instances[1] > 0 { mul(&object, &instance) } else { object };
            let clip = mul(view, &world);
            if d.flags & scene::UNCULLED == 0 && outside(&clip, g) {
                continue;
            }
            let (normal, sign) = normals(&world);
            // The reverse side in the hardware's terms is three's front.
            self.put("facing.scale", &[2.0 * sign]);
            self.put("facing.offset", &[-sign]);
            if d.nodes.digest != 0 {
                self.put("instanceIndex", &[n as f32]);
                self.put("instance", instance[..3].as_flattened());
                self.put("instanceNormal", normals(&instance).0.as_flattened());
            }
            let side = if d.flags & scene::DOUBLE_SIDED != 0 || d.shape != 0 || wire {
                gpu::FRONT | gpu::BACK
            } else if (d.flags & scene::BACK_SIDE != 0) == (sign > 0.0) {
                gpu::FRONT
            } else {
                gpu::BACK
            };
            let (tests, writes) = (d.flags & scene::DEPTH_TEST != 0, d.flags & scene::DEPTH_WRITE != 0);
            let depth = match (tests, writes) {
                (true, true) => gpu::OPAQUE,
                (true, false) => gpu::LESS_EQUAL | gpu::EARLY_Z,
                (false, writes) => gpu::ALWAYS | if writes { gpu::Z_WRITE } else { 0 },
            };
            pass.config(side | depth);
            self.put("clip", clip.as_flattened());
            self.put("world", world[..3].as_flattened());
            self.put("normal", normal.as_flattened());
            self.put("color", &[d.colour[0] * tint[0], d.colour[1] * tint[1], d.colour[2] * tint[2], d.colour[3]]);
            let fs = arena.stream(&self.bundle.materials[material].fs, &self.env)?;
            for mesh in &meshes {
                pass.draw_with(arena, &self.bundle.materials[material], fs, &self.env, mesh)?;
            }
        }
        Ok(())
    }
    /// Draws the triangle over the whole target.
    fn cover(&mut self, arena: &mut Arena, pass: &mut Pass, program: u32, config: u32) -> io::Result<()> {
        let Some(material) = self.program(Program(program, 0)) else { return Ok(()) };
        pass.config(gpu::FRONT | gpu::BACK | config);
        pass.draw(arena, &self.bundle.materials[material], &self.env, &self.quad)
    }
    /// The HUD, over everything.
    fn overlay(&mut self, arena: &mut Arena, pass: &mut Pass) -> io::Result<()> {
        let Some(hud) = &self.hud else { return Ok(()) };
        match self.bundle.materials.iter().find(|m| m.name == "hud") {
            Some(material) => hud.draw(pass, arena, material, &self.env),
            None => {
                if !self.missing.iter().any(|m| m == "hud") {
                    self.missing.push("hud".into());
                }
                Ok(())
            }
        }
    }
    /// The lists of one frame, in the order they run. `turn` is 1 or -1 for a
    /// panel that lies on its side, 0 for one that stands.
    pub fn frame(&mut self, scene: &Scene, heap: &mut Heap, slot: &mut Slot, target: Target, turn: f32) -> io::Result<Vec<[List; 2]>> {
        let f = &scene.frame;
        let map = &*heap.map.clone();
        slot.arena.reset();
        let camera = &f.camera;
        let mut view = rows(&camera[..16]);
        if turn != 0.0 {
            view.swap(0, 1);
            view[0] = view[0].map(|v| v * turn);
            view[1] = view[1].map(|v| -v * turn);
        }
        // z = a w + b for every point: three's perspective.
        let a = dot3(&view[2], &view[3]) / dot3(&view[3], &view[3]);
        let b = view[2][3] - a * view[3][3];
        self.put("depthA", &[0.5 + 0.5 * a]);
        self.put("depthB", &[0.5 * b]);
        self.put("camera", &camera[16..19]);
        self.put("exposure", &[camera[30]]);
        self.put("ahead", &camera[25..28]);
        let (up, across) = (camera[28], camera[28] * camera[29]);
        let scaled = |at: usize, by: f32| [camera[at] * by, camera[at + 1] * by, camera[at + 2] * by];
        let (x, y) = if turn != 0.0 { (scaled(22, up * turn), scaled(19, -across * turn)) } else { (scaled(19, across), scaled(22, up)) };
        self.put("rayX", &x);
        self.put("rayY", &y);
        self.put("rayZ", &camera[25..28]);
        // Right, up and back are the rows of the view's rotation.
        let axis = |at: usize, by: f32| -> [f32; 4] {
            let v: [f32; 3] = std::array::from_fn(|k| camera[at + k] * by);
            [v[0], v[1], v[2], -(0..3).map(|k| v[k] * camera[16 + k]).sum::<f32>()]
        };
        self.put("view", [axis(19, 1.0), axis(22, 1.0), axis(25, -1.0)].as_flattened());
        let l = &f.lights;
        self.put("sunDirection", &l[..3]);
        self.put("sunColor", &l[3..6]);
        // Programs read as many as shine, from the first.
        let shining: Vec<usize> = (0..3).filter(|&n| f.point(n)[4..7].iter().any(|&c| c > 0.0)).collect();
        for (n, &light) in shining.iter().enumerate() {
            self.put(["point0", "point1", "point2"][n], &f.point(light)[..4]);
            self.put(["pointColor0", "pointColor1", "pointColor2"][n], &f.point(light)[4..7]);
        }
        self.put("skyLight", &l[30..33]);
        self.put("groundLight", &l[33..36]);
        self.put("fogColor", &f.fog[..3]);
        self.put("fogDensity", &[f.fog[3] * std::f32::consts::LOG2_E]);
        let s = &f.sky.values;
        if f.sky.on {
            for (n, name) in ["zenith", "horizon", "ground", "skySun", "skySunColor"].into_iter().enumerate() {
                self.put(name, &s[n * 3..n * 3 + 3]);
            }
        } else {
            for name in ["zenith", "horizon", "ground"] {
                self.put(name, &f.clear[..3]);
            }
            self.put("skySunColor", &[0.0; 3]);
        }
        let around = if f.environment != 0 { self.map(scene, heap, f.environment, Usage::Environment)? } else { self.studio(&f.sky, heap)? };
        self.sampler(4, around);

        let mut lists = Vec::new();
        let [front, back, small] = &mut slot.tiles;
        let arena = &mut slot.arena;
        let clear = u32::from_le_bytes([f.clear[0], f.clear[1], f.clear[2], 1.0].map(|c| (c.max(0.0).sqrt().min(1.0) * 255.0) as u8));
        let sky = |me: &mut Self, arena: &mut Arena, pass: &mut Pass| if f.sky.on { me.cover(arena, pass, Program::SKY, gpu::LESS_EQUAL | gpu::EARLY_Z) } else { Ok(()) };
        let set = |me: &mut Self, t: &Target| {
            let [w, h] = t.size.map(|n| 1.0 / n as f32);
            me.env.set(&me.bundle, "screen.invX", w);
            me.env.set(&me.bundle, "screen.invY", h);
            // From a pixel of the target to the upright picture's 0..1.
            let (u, v, size) = if turn == 0.0 { ([w, 0.0, 0.0], [0.0, h, 0.0], t.size) } else if turn > 0.0 { ([0.0, h, 0.0], [-w, 0.0, 1.0], [t.size[1], t.size[0]]) } else { ([0.0, -h, 1.0], [w, 0.0, 0.0], [t.size[1], t.size[0]]) };
            for (names, values) in [(["screen.ux", "screen.uy", "screen.u"], u), (["screen.vx", "screen.vy", "screen.v"], v)] {
                names.iter().zip(values).for_each(|(name, value)| me.put(name, &[value]));
            }
            me.put("screen.width", &[size[0] as f32]);
            me.put("screen.height", &[size[1] as f32]);
        };
        if let Some(p) = &f.shadow {
            let bus = match self.shadow {
                Some(bus) => bus,
                None => {
                    let bus = heap.alloc((SHADOW * SHADOW * 4) as usize, 4096)?.bus;
                    self.sampler(8, texture::config(Format::Rgba8888, [SHADOW; 2], 1, bus, Sampler { wrap: [1, 1], nearest: true, ..Default::default() }));
                    *self.shadow.insert(bus)
                }
            };
            let light = rows(&p[..16]);
            // To the map's texels, first row up, and the depth in 0..1.
            let texel = p[16] / SHADOW as f32;
            let along = dot3(&light[2], &light[2]).sqrt();
            for (row, by, name) in [(0, 0.5, ["shadowX", "shadowX0"]), (1, -0.5, ["shadowY", "shadowY0"]), (2, 0.5, ["shadowZ", "shadowZ0"])] {
                self.put(name[0], &std::array::from_fn::<_, 3, _>(|k| light[row][k] * by));
                self.put(name[1], &[light[row][3] * by + 0.5]);
            }
            self.put("shadowTexel", &[1.0 / SHADOW as f32]);
            let t = Target { tiled: true, ..Target::new(bus, [SHADOW; 2]) };
            if slot.shadow.is_none() {
                slot.shadow = Some(Tiles::new(heap, 1 << 20)?);
            }
            let tiles = slot.shadow.as_ref().unwrap();
            let mut pass = Pass::new(t, tiles);
            // A border stays as far as it can be: outside the map the sun shines.
            pass.clip([[1, SHADOW - 1]; 2]);
            pass.view(&self.bundle, &mut self.env);
            set(self, &t);
            for d in scene.casters() {
                self.draw(scene, heap, arena, &mut pass, d, scene.caster(d), &light, None)?;
            }
            lists.push(pass.finish(map, arena, tiles, u32::MAX)?);
            // What is lit reads from a little above its surface.
            self.put("shadowOffset", &[1.5 * texel]);
            self.put("shadowZ0", &[light[2][3] * 0.5 + 0.5 - texel * along * 0.5]);
        }
        if f.mirror.on {
            let t = Target { tiled: true, multisample: true, ..Target::new(self.mirror, MIRROR) };
            let mut pass = Pass::new(t, back);
            pass.view(&self.bundle, &mut self.env);
            set(self, &t);
            for d in scene.draws(true).filter(|d| d.flags & scene::TRANSPARENT == 0 && d.shape == 0) {
                self.draw(scene, heap, arena, &mut pass, d, scene.program(d), &view, Some(f.mirror.height))?;
            }
            sky(self, arena, &mut pass)?;
            lists.push(pass.finish(map, arena, back, clear)?);
        }
        let mut pass = Pass::new(target, front);
        pass.view(&self.bundle, &mut self.env);
        pass.line_width(2.0);
        set(self, &target);
        let blended = |d: &Draw| d.flags & (scene::TRANSPARENT | scene::ADDITIVE) != 0;
        for d in scene.draws(false).filter(|d| !blended(d)) {
            self.draw(scene, heap, arena, &mut pass, d, scene.program(d), &view, None)?;
        }
        if f.mirror.on {
            let mut floor = f.mirror.floor.clone();
            floor.flags = scene::DOUBLE_SIDED | scene::DEPTH_TEST | scene::DEPTH_WRITE;
            self.put("floorShare", &[1.0 - (1.0 - f.mirror.share).clamp(0.15, 0.95)]);
            self.draw(scene, heap, arena, &mut pass, &floor, scene.floor(), &view, None)?;
        }
        sky(self, arena, &mut pass)?;
        for d in scene.draws(false).filter(|d| blended(d)) {
            self.draw(scene, heap, arena, &mut pass, d, scene.program(d), &view, None)?;
        }
        if let Some([threshold, intensity]) = f.glow {
            let clamp = |bus: u32, size: [u32; 2]| texture::config(Format::Rgba8888, size, 1, bus, Sampler { wrap: [1, 1], ..Default::default() });
            // What the last frame left.
            self.put("glowIntensity", &[intensity]);
            self.put("threshold", &[threshold]);
            self.sampler(7, clamp(self.glow[0], GLOW));
            self.cover(arena, &mut pass, Program::GLOW, gpu::ALWAYS)?;
            self.overlay(arena, &mut pass)?;
            (self.draws, self.triangles) = (pass.draws, pass.triangles);
            lists.push(pass.finish(map, arena, front, clear)?);
            // The view lies in rows; `target.row` is a power of two.
            let view = texture::config(Format::Raster8888, [target.row, target.size[1]], 1, target.bus, Sampler { wrap: [1, 1], ..Default::default() });
            self.put("sourceScale", &[target.size[0] as f32 / target.row as f32, 1.0]);
            let side = if scene.count % 2 == 0 { 1.9 } else { -1.9 };
            self.put("extractStep", &[side / target.row as f32, 2.0 / target.size[1] as f32]);
            for (program, source, to, step) in [
                (Program::EXTRACT, view, self.glow[1], [0.0; 2]),
                (Program::BLUR, clamp(self.glow[1], GLOW), self.glow[2], [1.25 / GLOW[0] as f32, 0.0]),
                (Program::BLUR, clamp(self.glow[2], GLOW), self.glow[0], [0.0, 1.25 / GLOW[1] as f32]),
            ] {
                let t = Target { tiled: true, ..Target::new(to, GLOW) };
                let mut pass = Pass::new(t, small);
                pass.view(&self.bundle, &mut self.env);
                set(self, &t);
                self.sampler(6, source);
                self.put("blurStep", &step);
                self.cover(arena, &mut pass, program, gpu::ALWAYS)?;
                lists.push(pass.finish(map, arena, small, 0)?);
            }
        } else {
            self.overlay(arena, &mut pass)?;
            (self.draws, self.triangles) = (pass.draws, pass.triangles);
            lists.push(pass.finish(map, arena, front, clear)?);
        }
        Ok(lists)
    }
}

fn part(words: &[u32], indices: &[u16], mut put: impl FnMut(&[u8]) -> io::Result<u32>) -> io::Result<Mesh> {
    let as_bytes = |p: *const u8, len: usize| unsafe { std::slice::from_raw_parts(p, len) };
    let vertices = put(as_bytes(words.as_ptr().cast(), words.len() * 4))?;
    let count = (words.len() / WORDS) as u32;
    let first = if indices.is_empty() { 0 } else { put(as_bytes(indices.as_ptr().cast(), indices.len() * 2))? };
    Ok(Mesh { vertices, stride: (WORDS * 4) as u32, indices: first, count: if indices.is_empty() { count } else { indices.len() as u32 }, last: count.saturating_sub(1), ..Default::default() })
}
/// Whether the sphere around a geometry is outside one of the view's planes.
fn outside(clip: &Rows, g: &Geometry) -> bool {
    let c = [g.center[0], g.center[1], g.center[2], 1.0];
    let far = |sign: f32, k: usize| {
        let plane: [f32; 4] = std::array::from_fn(|n| clip[3][n] + sign * clip[k][n]);
        dot3(&plane, &c) + plane[3] < -g.radius * dot3(&plane, &plane).sqrt()
    };
    !g.dynamic && (0..3).any(|k| far(1.0, k) || far(-1.0, k))
}

fn studio(sky: &Sky, size: [u32; 2]) -> Vec<u8> {
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t.clamp(0.0, 1.0);
    let mut out = Vec::new();
    for y in 0..size[1] {
        for x in 0..size[0] {
            // The inverse of the mapping in `materials.ts`: a diamond around the
            // vertical axis, and the height by itself.
            let (u, up) = ((x as f32 + 0.5) / size[0] as f32, 1.0 - 2.0 * (y as f32 + 0.5) / size[1] as f32);
            let (rx, front) = if u < 0.5 { (4.0 * u - 1.0, 1.0) } else { (3.0 - 4.0 * u, -1.0) };
            let (dx, dz) = (rx, front * (1.0 - rx.abs()));
            let r = (1.0 - up * up).max(0.0).sqrt() / (dx * dx + dz * dz).sqrt().max(1e-4);
            let d = [dx * r, up, dz * r];
            let v = &sky.values;
            let toward: f32 = (0..3).map(|k| d[k] * v[9 + k]).sum::<f32>().max(0.0);
            // Two long lights overhead and a tall one at the side.
            let edge = |v: f32, half: f32, soft: f32| ((half - v.abs()) / soft + 0.5).clamp(0.0, 1.0);
            let bars = if up > 0.05 { [(-0.75, 0.9), (0.85, 0.7)].map(|(at, by)| edge(d[0] / up - at, 0.22, 0.12) * edge(d[2] / up, 1.6, 0.3) * by).iter().sum::<f32>() } else { 0.0 };
            let side = edge(d[1] - 0.1, 0.42, 0.1) * edge((d[2] / d[0].abs().max(1e-3)) + 0.35, 0.16, 0.08) * if d[0] < 0.0 { 0.55 } else { 0.0 };
            for c in 0..3 {
                let base = if up >= 0.0 { mix([0.35, 0.50, 0.75][c], [0.03, 0.11, 0.37][c], up) } else { mix([0.26, 0.20, 0.16][c], [0.02, 0.016, 0.022][c], -up) };
                let own = if up >= 0.0 { mix(v[3 + c], v[c], up.sqrt()) } else { mix(v[3 + c], v[6 + c], (-up).sqrt()) };
                let light = base * 0.55 + own * 0.6 + v[12 + c] * (toward.powi(14) * 0.35 + toward.powi(90)) + bars + side;
                out.push((light.clamp(0.0, 1.0).sqrt() * 255.0) as u8);
            }
            out.push(255);
        }
    }
    out
}
