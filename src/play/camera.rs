//! Where the picture is taken from, and what is in it.
use threert_still::Shot;

pub type Vec3 = [f32; 3];
pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] + b[k])
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] - b[k])
}
pub fn scale(a: Vec3, b: f32) -> Vec3 {
    a.map(|v| v * b)
}
pub fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}
/// 0 up to `a`, 1 from `b` on, and smooth between them.
pub fn ramp(x: f32, a: f32, b: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Directions from -pi on in which a place knows its highest ground.
pub const AROUND: usize = 16;

#[derive(Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    /// Right and up, divided by the tangents of the half angles, and forward.
    pub axes: [Vec3; 3],
    pub tan: [f32; 2],
    /// Nothing above this matters: 1 is the top of the picture, -1 its bottom.
    top: f32,
    /// A quarter turn of the picture, for a panel that lies on its side: 1 puts
    /// its top at the panel's right edge, -1 at the left.
    pub turn: f32,
    /// z in clip space is the first times w plus the second.
    depth: [f32; 2],
}
/// The scene ends at 0.998 of the depth range; the dome is behind it.
const fn depth(near: f32, far: f32) -> [f32; 2] {
    [0.998 * (far + near) / (far - near), -0.998 * 2.0 * near * far / (far - near)]
}
impl Camera {
    /// What a script asked for (`vc4rt still`), in a picture so much wider than high.
    pub fn of(shot: &Shot, aspect: f32, turn: f32) -> Self {
        let tan = shot.tan(aspect);
        let axes = [scale(shot.right, 1.0 / tan[0]), scale(shot.up, 1.0 / tan[1]), shot.forward];
        Self { eye: shot.eye, axes, tan, top: 1.0, turn, depth: depth(shot.near, shot.far) }
    }
    pub fn new(eye: Vec3, yaw: f32, pitch: f32, tan: [f32; 2], turn: f32) -> Self {
        let ((sy, cy), (sp, cp)) = (yaw.sin_cos(), pitch.sin_cos());
        let axes = [scale([sy, -cy, 0.0], 1.0 / tan[0]), scale([-sp * cy, -sp * sy, cp], 1.0 / tan[1]), [cp * cy, cp * sy, sp]];
        Self { eye, axes, tan, top: 1.0, turn, depth: Self::DEPTH }
    }
    /// The same view reflected in the plane through height `z` below the eye
    /// with slopes `sx`, `sy`.
    pub fn mirror(&self, [sx, sy, z]: Vec3) -> Self {
        let n = [-sx, -sy, 1.0];
        let k = 2.0 / dot(n, n);
        let eye = sub(self.eye, scale(n, k * (self.eye[2] - z)));
        Self { eye, axes: self.axes.map(|a| sub(a, scale(n, k * dot(a, n)))), ..*self }
    }
    /// What a program with `perspective` needs: z of the depth buffer is the first plus the second divided by w.
    pub fn depths(&self) -> [f32; 2] {
        [0.5 + 0.5 * self.depth[0], 0.5 * self.depth[1]]
    }
    /// The street's.
    pub const DEPTH: [f32; 2] = depth(0.125, 790.0);
    /// A frame with these columns, `offset` from the eye, to clip space with z
    /// in -w..w.
    pub fn place(&self, columns: [Vec3; 3], offset: Vec3) -> [f32; 16] {
        let [x, y, f] = self.axes;
        let [x, y] = if self.turn != 0.0 { [scale(y, self.turn), scale(x, -self.turn)] } else { [x, y] };
        let [a, b] = self.depth;
        let row = |v: Vec3, more: f32| [dot(v, columns[0]), dot(v, columns[1]), dot(v, columns[2]), dot(v, offset) + more];
        let depth = row(scale(f, a), b);
        let rows = [row(x, 0.0), row(y, 0.0), depth, row(f, 0.0)];
        std::array::from_fn(|n| rows[n / 4][n % 4])
    }
    /// Local units at `origin` to clip space.
    pub fn matrix(&self, origin: Vec3, unit: f32) -> [f32; 16] {
        self.place([[unit, 0.0, 0.0], [0.0, unit, 0.0], [0.0, 0.0, unit]], sub(origin, self.eye))
    }
    /// The pixels of a target at or below `top`.
    pub fn window(&self, size: [u32; 2]) -> [[u32; 2]; 2] {
        let mut window = size.map(|n| [0, n]);
        let (axis, up) = if self.turn != 0.0 { (0, self.turn > 0.0) } else { (1, false) };
        let n = size[axis] as f32;
        let edge = (n * 0.5 * (1.0 + self.top)).ceil().clamp(1.0, n) as u32;
        window[axis] = if up { [0, edge] } else { [size[axis] - edge, size[axis]] };
        window
    }
    /// Lowers `top` to the highest ground: `rise` holds its slope from the eye
    /// in directions all around.
    pub fn below(mut self, yaw: f32, pitch: f32, rise: &[f32; AROUND]) -> Self {
        let (sp, cp) = pitch.sin_cos();
        let (wide, step) = (self.tan[0].atan(), std::f32::consts::TAU / AROUND as f32);
        let mut top: f32 = -1.0;
        for (n, &slope) in rise.iter().enumerate() {
            let turn = std::f32::consts::PI;
            let off = ((n as f32 + 0.5) * step - turn - yaw).rem_euclid(2.0 * turn);
            let off = if off > turn { off - 2.0 * turn } else { off };
            if off.abs() < wide + step {
                for a in [off - step * 0.5, off, off + step * 0.5].map(|a| a.clamp(-wide, wide).cos()) {
                    top = top.max((cp * slope - sp * a) / (cp * a + sp * slope).max(0.05) / self.tan[1]);
                }
            }
        }
        // Ripples reach a little beyond.
        self.top = (top + 0.06).clamp(-0.98, 1.0);
        self
    }
    /// What is in the picture is in front of all of these: `x a + y b + z c + d` is
    /// at least 0.
    pub fn planes(&self) -> [[f32; 4]; 5] {
        self.normals().map(|n| [n[0], n[1], n[2], -dot(n, self.eye)])
    }
    fn normals(&self) -> [Vec3; 5] {
        let [x, y, f] = self.axes;
        [f, sub(f, x), sub(f, scale(x, -1.0)), sub(scale(f, self.top), y), sub(f, scale(y, -1.0))]
    }
    /// The square of the distance to a box, if some of it is in the picture.
    pub fn distance2(&self, center: Vec3, half: Vec3) -> Option<f32> {
        let d = sub(center, self.eye);
        for n in self.normals() {
            if dot(n, d) < -(n[0].abs() * half[0] + n[1].abs() * half[1] + n[2].abs() * half[2]) {
                return None;
            }
        }
        let q: Vec3 = std::array::from_fn(|k| (d[k].abs() - half[k]).max(0.0));
        Some(dot(q, q))
    }
    pub fn sees(&self, center: Vec3, radius: f32) -> bool {
        self.distance2(center, [radius; 3]).is_some()
    }
    /// Pixels to a metre at `distance`, in a picture this many pixels high.
    pub fn pixels(&self, distance: f32, height: f32) -> f32 {
        0.5 * height / (self.tan[1] * distance.max(0.05))
    }
}
