//! The ground the traveller walks on: `walk/district.ts` as EdinburghRT's Vita
//! cook wrote it, the height of the paving and where there is room to stand.
use super::data::Reader;
use std::io;

pub struct Ground {
    origin: [f32; 2],
    scale: f32,
    /// First column and heights in millimetres over 70 m; 0 is no paving.
    rows: Vec<(i32, Vec<u16>)>,
    mask: Vec<u8>,
}
const MASK: [i32; 2] = [1984, 1120];
const DATUM: f32 = 70.0;

impl Ground {
    pub fn load(dir: &str) -> io::Result<Self> {
        let bytes = std::fs::read(format!("{dir}/paths.bin"))?;
        let mut r = Reader::new(&bytes, b"ENV1")?;
        // The first grid leaves out obstacles; the game asks the mask for those.
        let mut grids = (0..2).map(|_| -> io::Result<_> {
            let [x, y, scale] = r.floats()?;
            let height = [r.word()?, r.word()?][1];
            let rows = (0..height)
                .map(|_| {
                    let (first, count) = (r.half()? as i32, r.half()? as usize);
                    Ok((first, super::data::halves(r.take(count * 2)?)))
                })
                .collect::<io::Result<Vec<_>>>()?;
            Ok(([x, y], scale, rows))
        });
        let _ = grids.next().unwrap()?;
        let (origin, scale, rows) = grids.next().unwrap()?;
        let district = std::fs::read(format!("{dir}/district.bin"))?;
        let mut r = Reader::new(&district, b"EWK1")?;
        if [r.word()?, r.word()?].map(|n| n as i32) != MASK || r.floats()? != [-64.0, 295.0, 16.0] {
            return Err(io::Error::other("another district"));
        }
        let mask = r.take((MASK[0] * MASK[1] / 8) as usize)?.to_vec();
        Ok(Self { origin, scale, rows, mask })
    }
    fn read(&self, i: i32, j: i32) -> u16 {
        self.rows.get(j as usize).and_then(|(first, row)| row.get(i.wrapping_sub(*first) as usize)).copied().unwrap_or(0)
    }
    /// Height of the paving between its samples; 0 where there is none.
    pub fn elevation(&self, x: f32, y: f32) -> f32 {
        let [u, v] = [(x - self.origin[0]) * self.scale, (y - self.origin[1]) * self.scale];
        let (i, j) = (u.floor() as i32, v.floor() as i32);
        let q = [self.read(i, j), self.read(i + 1, j), self.read(i, j + 1), self.read(i + 1, j + 1)];
        let Some(&some) = q.iter().find(|&&h| h != 0) else { return 0.0 };
        let [a, b, c, d] = q.map(|h| if h == 0 { some } else { h } as f32);
        let (s, t) = (u - i as f32, v - j as f32);
        let low = a + (b - a) * s;
        DATUM + 0.001 * (low + (c + (d - c) * s - low) * t)
    }
    /// The nearest sample.
    fn paving(&self, x: f32, y: f32) -> f32 {
        let [i, j] = [(x - self.origin[0]) * self.scale, (y - self.origin[1]) * self.scale].map(|v| (v + 0.5).floor() as i32);
        match self.read(i, j) {
            0 => 0.0,
            h => DATUM + 0.001 * h as f32,
        }
    }
    /// The plane the street lies in around (x, y): its slopes and its height,
    /// which is `level` where nothing is paved.
    pub fn plane(&self, x: f32, y: f32, level: f32) -> [f32; 3] {
        let slope = |a: f32, b: f32| {
            let (p, q) = (self.paving(x + a, y + b), self.paving(x - a, y - b));
            if p == 0.0 || q == 0.0 { 0.0 } else { ((p - q) / 16.0).clamp(-0.12, 0.12) }
        };
        let here = self.paving(x, y);
        [slope(8.0, 0.0), slope(0.0, 8.0), if here > 0.0 { here } else { level }]
    }
    fn clear(&self, x: f32, y: f32) -> bool {
        let (i, j) = (((x + 64.0) * 16.0 + 0.5).floor() as i32, ((y - 295.0) * 16.0 + 0.5).floor() as i32);
        let at = (j * MASK[0] + i) as usize;
        (0..MASK[0]).contains(&i) && (0..MASK[1]).contains(&j) && self.mask[at >> 3] & 1 << (at & 7) != 0
    }
    /// Whether something `r` wide has room there.
    pub fn inside(&self, x: f32, y: f32, r: f32) -> bool {
        self.clear(x, y) && self.clear(x - r, y) && self.clear(x + r, y) && self.clear(x, y - r) && self.clear(x, y + r)
    }
}
