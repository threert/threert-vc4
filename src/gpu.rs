//! One frame's memory and lists: binning, shader records, uniform streams and
//! the render list that plays the tile lists back.
use crate::{
    bundle::{Bundle, Material, Program, CONST, STEP, VALUE},
    cl::{self, Cl},
    mem::{Block, Heap, Mapping},
};
use std::io;

pub const FRONT: u32 = 1;
pub const BACK: u32 = 1 << 1;
/// Depth passes when nearer or equal.
pub const LESS_EQUAL: u32 = 3 << 12;
pub const ALWAYS: u32 = 7 << 12;
pub const Z_WRITE: u32 = 1 << 15;
pub const EARLY_Z: u32 = 1 << 16;
pub const EARLY_Z_WRITE: u32 = 1 << 17;
/// Opaque geometry: tested early and late, written in both.
pub const OPAQUE: u32 = LESS_EQUAL | Z_WRITE | EARLY_Z | EARLY_Z_WRITE;

/// The values programs read by name, and the samplers' configuration words.
pub struct Env {
    pub values: Vec<u32>,
    pub textures: Vec<[u32; 3]>,
}
impl Env {
    pub fn new(bundle: &Bundle) -> Self {
        Self { values: vec![0; bundle.names.len()], textures: vec![[0; 3]; bundle.names.len()] }
    }
    pub fn set(&mut self, bundle: &Bundle, name: &str, value: f32) {
        if let Some(n) = bundle.name(name) {
            self.values[n] = value.to_bits();
        }
    }
    pub fn texture(&mut self, bundle: &Bundle, name: &str, config: [u32; 3]) {
        if let Some(n) = bundle.name(name) {
            self.textures[n] = config;
        }
    }
}

/// Memory carved front to back once per frame. The CPU writes a cached copy;
/// `flush` sends what is new to the GPU's memory in one run.
pub struct Arena {
    block: Block,
    copy: Vec<u8>,
    used: usize,
    sent: usize,
    steps: Vec<f32>,
}
impl Arena {
    pub fn new(heap: &mut Heap, size: usize) -> io::Result<Self> {
        Ok(Self { block: heap.alloc(size, 4096)?, copy: vec![0; size], used: 0, sent: 0, steps: Vec::new() })
    }
    pub fn reset(&mut self) {
        self.used = 0;
        self.sent = 0;
    }
    pub fn flush(&mut self, map: &Mapping) {
        self.used = self.used.next_multiple_of(16);
        map.copy(self.block.offset + self.sent, &self.copy[self.sent..self.used]);
        self.sent = self.used;
    }
    pub fn used(&self) -> usize {
        self.used
    }
    /// A place in the copy, and the GPU's address of it.
    fn take(&mut self, size: usize, align: usize) -> io::Result<(usize, u32)> {
        let at = self.used.next_multiple_of(align);
        if at + size > self.copy.len() {
            return Err(io::Error::other(format!("frame arena: {size} bytes do not fit in {}", self.copy.len())));
        }
        self.used = at + size;
        Ok((at, self.block.bus + at as u32))
    }
    pub fn write(&mut self, bytes: &[u8], align: usize) -> io::Result<u32> {
        let (at, bus) = self.take(bytes.len(), align)?;
        self.copy[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(bus)
    }
    /// Writes a program's uniform stream and returns its address.
    pub fn stream(&mut self, program: &Program, env: &Env) -> io::Result<u32> {
        let (at, bus) = self.take(program.uniforms.len() * 4, 4)?;
        self.steps.clear();
        for step in &program.steps {
            let made = step.run(|(kind, value)| match kind {
                CONST => f32::from_bits(value),
                VALUE => f32::from_bits(env.values[value as usize]),
                _ => self.steps[value as usize],
            });
            self.steps.push(made);
        }
        for (to, &(kind, value)) in self.copy[at..].chunks_exact_mut(4).zip(&program.uniforms) {
            let word = match kind {
                CONST => value,
                VALUE => env.values[value as usize],
                STEP => self.steps[value as usize].to_bits(),
                texture => env.textures[value as usize][texture as usize - 2],
            };
            to.copy_from_slice(&word.to_le_bytes());
        }
        Ok(bus)
    }
}

/// The binner's memory: a tile state array and room for the tile lists.
pub struct Tiles {
    state: Block,
    pub lists: Block,
}
impl Tiles {
    pub fn new(heap: &mut Heap, size: usize) -> io::Result<Self> {
        Ok(Self { state: heap.alloc(48 * 64 * 64, 4096)?, lists: heap.alloc(size, 4096)? })
    }
}

#[derive(Clone, Copy)]
pub struct Target {
    pub bus: u32,
    pub size: [u32; 2],
    pub multisample: bool,
    /// The layout textures are read in; the width is a multiple of 32.
    pub tiled: bool,
    /// First and last pixel to draw, across and down; tiles outside keep what
    /// they have.
    pub window: [[u32; 2]; 2],
    /// Pixels from one row to the next, with those outside the picture.
    pub row: u32,
}
impl Target {
    pub fn new(bus: u32, size: [u32; 2]) -> Self {
        Self { bus, size, multisample: false, tiled: false, window: size.map(|n| [0, n]), row: size[0] }
    }
    fn tile(&self) -> u32 {
        if self.multisample { 32 } else { 64 }
    }
    fn tiles(&self) -> [u32; 2] {
        self.size.map(|n| n.div_ceil(self.tile()))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Shape {
    Points = 0,
    Lines = 1,
    LineLoop = 2,
    LineStrip = 3,
    #[default]
    Triangles = 4,
}
/// Geometry in GPU memory: interleaved vertices and 16-bit indices, or none for
/// vertices in their order.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mesh {
    pub vertices: u32,
    /// Bytes from one vertex to the next.
    pub stride: u32,
    /// Address and stride of the buffers after the first.
    pub more: [(u32, u32); 4],
    pub indices: u32,
    pub count: u32,
    pub last: u32,
    pub shape: Shape,
}

pub struct Pass {
    pub target: Target,
    list: Cl,
    config: u32,
    pub draws: usize,
    pub triangles: usize,
}

/// A stage's list in memory: first byte and the byte after the last.
#[derive(Clone, Copy, Debug)]
pub struct List {
    pub start: u32,
    pub end: u32,
    /// Where in the memory the renderer's list waits for the binner's, four bytes long. 0 in one that waits for nobody.
    pub wait: usize,
}
impl List {
    /// The binner is done: whoever starts this one does not have to wait any more.
    pub fn go(&self, map: &Mapping) {
        if self.wait != 0 {
            map.write(self.wait, u32::from_ne_bytes([cl::NOP; 4]));
        }
    }
}

impl Pass {
    pub fn new(target: Target, tiles: &Tiles) -> Self {
        let [w, h] = target.size;
        let [tx, ty] = target.tiles();
        let mut list = Cl::default();
        // 32-byte initial blocks (the render list computes their addresses),
        // 256-byte blocks after them, tile states set by the hardware.
        let flags = target.multisample as u8 | (1 << 2) | (0 << 3) | (3 << 5);
        list.u8(cl::TILE_BINNING_MODE).u32(tiles.lists.bus).u32(tiles.lists.size as u32).u32(tiles.state.bus).u8(tx as u8).u8(ty as u8).u8(flags);
        list.u8(cl::START_TILE_BINNING);
        list.u8(cl::PRIMITIVE_LIST_FORMAT).u8(0x12);
        list.u8(cl::VIEWPORT_OFFSET).u16((w * 8) as u16).u16((h * 8) as u16);
        list.u8(cl::CLIPPER_XY_SCALING).f32(w as f32 * 8.0).f32(-(h as f32) * 8.0);
        list.u8(cl::CLIPPER_Z_SCALING).f32(0.5).f32(0.5);
        let mut pass = Self { target, list, config: u32::MAX, draws: 0, triangles: 0 };
        pass.clip(target.window);
        pass
    }
    /// The uniforms every vertex program reads. Clip space has y up and z in
    /// -w..w, as three's WebGL projection matrices give.
    pub fn view(&self, bundle: &Bundle, env: &mut Env) {
        let [w, h] = self.target.size.map(|n| n as f32);
        env.set(bundle, "viewX", w * 8.0);
        env.set(bundle, "viewY", -h * 8.0);
        env.set(bundle, "viewZ", 0.5);
        env.set(bundle, "viewZ0", 0.5);
    }
    pub fn config(&mut self, config: u32) {
        let config = config | if self.target.multisample { 1 << 6 } else { 0 };
        if config != self.config {
            self.config = config;
            self.list.u8(cl::CONFIGURATION_BITS).u8(config as u8).u8((config >> 8) as u8).u8((config >> 16) as u8);
        }
    }
    pub fn draw(&mut self, arena: &mut Arena, material: &Material, env: &Env, mesh: &Mesh) -> io::Result<()> {
        let fs = arena.stream(&material.fs, env)?;
        self.draw_with(arena, material, fs, env, mesh)
    }
    /// Draws with a fragment stream written before: draws of one material share it.
    pub fn draw_with(&mut self, arena: &mut Arena, m: &Material, fs: u32, env: &Env, mesh: &Mesh) -> io::Result<()> {
        let (vs, cs) = (arena.stream(&m.vs, env)?, arena.stream(&m.cs, env)?);
        let mut record = [0u8; 36 + 8 * 7];
        // Clipping on; bit 0 marks a program that runs alone on its QPU.
        record[0] = (1 << 2) | (m.sized as u8) << 1 | !m.fs.threaded as u8;
        record[3] = m.fs.varyings;
        // The arrays of the vertex program, then those only the coordinate
        // program reads.
        let mut arrays: Vec<[u32; 2]> = Vec::with_capacity(8);
        for (program, at, place) in [(&m.vs, 14, 6), (&m.cs, 26, 7)] {
            let mut bytes = 0;
            for array in &program.arrays {
                let n = arrays.iter().position(|a| a == array).unwrap_or(arrays.len());
                let entry = 36 + 8 * n;
                if n == arrays.len() {
                    assert!(n < 7);
                    arrays.push(*array);
                    let [word, count] = *array;
                    let stream = m.streams.iter().rposition(|&first| first <= word).unwrap_or(0);
                    let (base, stride) = if stream == 0 { (mesh.vertices, mesh.stride) } else { mesh.more[stream - 1] };
                    record[entry..entry + 4].copy_from_slice(&(base + (word - m.streams[stream]) * 4).to_le_bytes());
                    record[entry + 4] = (count * 4 - 1) as u8;
                    record[entry + 5] = stride as u8;
                }
                record[entry + place] = bytes;
                record[at] |= 1 << n;
                bytes += (array[1] * 4) as u8;
            }
            record[at + 1] = bytes;
        }
        let arrays = arrays.len();
        let mut word = |at: usize, value: u32| record[at..at + 4].copy_from_slice(&value.to_le_bytes());
        word(4, m.fs.code);
        word(8, fs);
        word(16, m.vs.code);
        word(20, vs);
        word(28, m.cs.code);
        word(32, cs);
        let record = arena.write(&record[..36 + 8 * arrays], 16)?;
        self.list.u8(cl::GL_SHADER_STATE).u32(record | arrays as u32);
        self.primitives(mesh);
        Ok(())
    }
    /// The mesh again, with the shaders the list has.
    pub fn primitives(&mut self, mesh: &Mesh) {
        if mesh.indices != 0 {
            self.list.u8(cl::INDEXED_PRIMITIVES).u8(mesh.shape as u8 | (1 << 4)).u32(mesh.count).u32(mesh.indices).u32(mesh.last);
        } else {
            self.list.u8(cl::ARRAY_PRIMITIVES).u8(mesh.shape as u8).u32(mesh.count).u32(0);
        }
        self.draws += 1;
        if mesh.shape == Shape::Triangles {
            self.triangles += mesh.count as usize / 3;
        }
    }
    /// Keeps what follows inside a part of the window.
    pub fn clip(&mut self, [[x0, x1], [y0, y1]]: [[u32; 2]; 2]) {
        self.list.u8(cl::CLIP_WINDOW).u16(x0 as u16).u16(y0 as u16).u16((x1 - x0) as u16).u16((y1 - y0) as u16);
    }
    pub fn line_width(&mut self, pixels: f32) {
        self.list.u8(cl::LINE_WIDTH).f32(pixels);
    }
    /// Ends the lists. The renderer waits for the binner by the hardware's
    /// semaphore, so both can start at once.
    pub fn finish(mut self, map: &Mapping, arena: &mut Arena, tiles: &Tiles, clear: u32) -> io::Result<[List; 2]> {
        self.list.u8(cl::INCREMENT_SEMAPHORE).u8(cl::FLUSH);
        let t = self.target;
        let tx = t.tiles()[0];
        let [[x0, x1], [y0, y1]] = t.window.map(|[from, to]| [from / t.tile(), to.div_ceil(t.tile())]);
        let mut r = Cl::default();
        r.u8(cl::CLEAR_COLORS).u32(clear).u32(clear).u32(0x00ff_ffff).u8(0);
        r.u8(cl::TILE_RENDERING_MODE).u32(t.bus).u16(t.row as u16).u16(t.size[1] as u16).u16(t.multisample as u16 | (1 << 2) | (t.tiled as u16) << 6);
        r.u8(cl::TILE_COORDINATES).u8(0).u8(0).u8(cl::STORE_TILE_BUFFER_GENERAL).u16(0).u32(0);
        while r.len() % 4 != 0 {
            r.u8(cl::NOP);
        }
        let wait = r.len();
        r.u8(cl::WAIT_ON_SEMAPHORE).u8(cl::NOP).u8(cl::NOP).u8(cl::NOP);
        for y in y0..y1 {
            for x in x0..x1 {
                r.u8(cl::TILE_COORDINATES).u8(x as u8).u8(y as u8);
                r.u8(cl::BRANCH_TO_SUB_LIST).u32(tiles.lists.bus + (y * tx + x) * 32);
                r.u8(if x + 1 == x1 && y + 1 == y1 { cl::STORE_MS_TILE_BUFFER_AND_EOF } else { cl::STORE_MS_TILE_BUFFER });
            }
        }
        let [bin, render] = [&self.list, &r].map(|list| arena.write(&list.0, 16).map(|start| List { start, end: start + list.len() as u32, wait: 0 }));
        arena.flush(map);
        let (bin, render) = (bin?, render?);
        Ok([bin, List { wait: arena.block.offset + (render.start - arena.block.bus) as usize + wait, ..render }])
    }
}
