//! The compiler's output (`compiler/src/material.ts`, `bundle`).
use crate::mem::Heap;
use std::io;

pub const CONST: u32 = 0;
pub const VALUE: u32 = 1;
/// The result of one of the program's steps. From 2 to 4 are a texture's words.
pub const STEP: u32 = 5;

/// A value the CPU computes once per draw: `STEPS` in `compiler/src/once.ts`.
pub struct Step {
    pub op: u32,
    pub args: [(u32, u32); 3],
}
impl Step {
    pub fn run(&self, value: impl Fn((u32, u32)) -> f32) -> f32 {
        let [a, b, c] = self.args.map(value);
        let pick = |test: bool| if test { b } else { c };
        match self.op {
            0 => a + b,
            1 => a - b,
            2 => a * b,
            3 => a.min(b),
            4 => a.max(b),
            5 => a.abs().max(b.abs()),
            6 => 1.0 / a,
            7 => 1.0 / a.sqrt(),
            8 => a.exp2(),
            9 => a.log2(),
            10 => pick(a < 0.0),
            11 => pick(a >= 0.0),
            12 => pick(a == 0.0),
            _ => pick(a != 0.0),
        }
    }
}

pub struct Program {
    pub code: u32,
    /// (kind, constant or name index) for each word of the stream.
    pub uniforms: Vec<(u32, u32)>,
    pub steps: Vec<Step>,
    /// Runs of the vertex's words the program reads: the first and how many.
    pub arrays: Vec<[u32; 2]>,
    pub varyings: u8,
    pub threaded: bool,
}
pub struct Material {
    pub name: String,
    /// The vertex programs write a point's size.
    pub sized: bool,
    /// The vertex word each of the mesh's buffers starts with.
    pub streams: Vec<u32>,
    pub fs: Program,
    pub vs: Program,
    pub cs: Program,
}
pub struct Bundle {
    pub materials: Vec<Material>,
    pub names: Vec<String>,
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn word(&mut self) -> io::Result<u32> {
        let (word, rest) = self.0.split_first_chunk::<4>().ok_or_else(|| io::Error::other("the bundle ends early"))?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*word))
    }
    fn text(&mut self) -> io::Result<String> {
        let len = self.word()? as usize;
        let mut bytes = Vec::new();
        for _ in 0..len.div_ceil(4) {
            bytes.extend(self.word()?.to_le_bytes());
        }
        bytes.truncate(len);
        String::from_utf8(bytes).map_err(io::Error::other)
    }
    fn program(&mut self, heap: &mut Heap) -> io::Result<Program> {
        let (threaded, varyings, uniforms, length) = (self.word()? == 1, self.word()? as u8, self.word()?, self.word()? as usize);
        let uniforms = (0..uniforms).map(|_| Ok((self.word()?, self.word()?))).collect::<io::Result<Vec<_>>>()?;
        let count = self.word()?;
        let steps = (0..count)
            .map(|_| {
                let (op, count) = (self.word()?, self.word()?);
                let mut args = [(CONST, 0); 3];
                for arg in args.iter_mut().take(count as usize) {
                    *arg = (self.word()?, self.word()?);
                }
                Ok(Step { op, args })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let count = self.word()?;
        let arrays = (0..count).map(|_| Ok([self.word()?, self.word()?])).collect::<io::Result<Vec<_>>>()?;
        let mut code = Vec::with_capacity(length * 8);
        for _ in 0..length * 2 {
            code.extend(self.word()?.to_le_bytes());
        }
        Ok(Program { code: heap.upload(&code, 64)?.bus, uniforms, steps, arrays, varyings, threaded })
    }
}

impl Bundle {
    pub fn load(bytes: &[u8], heap: &mut Heap) -> io::Result<Self> {
        let mut r = Reader(bytes);
        if (r.word()?, r.word()?) != (0x4234_4356, 3) {
            return Err(io::Error::other("not a program bundle"));
        }
        let count = r.word()?;
        let materials = (0..count)
            .map(|_| {
                let (name, sized, count) = (r.text()?, r.word()? == 1, r.word()?);
                let streams = (0..count).map(|_| r.word()).collect::<io::Result<_>>()?;
                Ok(Material { name, sized, streams, fs: r.program(heap)?, vs: r.program(heap)?, cs: r.program(heap)? })
            })
            .collect::<io::Result<_>>()?;
        let count = r.word()?;
        let names = (0..count).map(|_| r.text()).collect::<io::Result<_>>()?;
        Ok(Self { materials, names })
    }
    pub fn material(&self, name: &str) -> usize {
        self.materials.iter().position(|m| m.name == name).unwrap_or_else(|| panic!("no material {name}"))
    }
    /// The slot of a uniform or a sampler, if a program uses it.
    pub fn name(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}
