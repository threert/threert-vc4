//! Where the picture is taken from, and what is in it.
use threert_still::Shot;

pub type Vec3 = [f32; 3];
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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

#[derive(Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    /// Right and up, divided by the tangents of the half angles, and forward.
    axes: [Vec3; 3],
    pub tan: [f32; 2],
    /// A quarter turn of the picture, for a panel that lies on its side: 1 puts
    /// its top at the panel's right edge, -1 at the left.
    turn: f32,
    /// z in clip space is the first times w plus the second.
    depth: [f32; 2],
}
impl Camera {
    /// What a script asked for (`vc4rt still`), in a picture so much wider than high. The scene ends at 0.998 of the depth
    /// range; the dome is behind it.
    pub fn of(shot: &Shot, aspect: f32, turn: f32) -> Self {
        let (tan, near, far) = (shot.tan(aspect), shot.near, shot.far);
        let axes = [scale(shot.right, 1.0 / tan[0]), scale(shot.up, 1.0 / tan[1]), shot.forward];
        Self { eye: shot.eye, axes, tan, turn, depth: [0.998 * (far + near) / (far - near), -0.998 * 2.0 * near * far / (far - near)] }
    }
    /// What a program with `perspective` needs: z of the depth buffer is the first plus the second divided by w.
    pub fn depths(&self) -> [f32; 2] {
        [0.5 + 0.5 * self.depth[0], 0.5 * self.depth[1]]
    }
    /// Local units at `origin` to clip space, with z in -w..w.
    pub fn matrix(&self, origin: Vec3, unit: f32) -> [f32; 16] {
        let offset = sub(origin, self.eye);
        let [x, y, f] = self.axes;
        let [x, y] = if self.turn != 0.0 { [scale(y, self.turn), scale(x, -self.turn)] } else { [x, y] };
        let [a, b] = self.depth;
        let row = |v: Vec3, more: f32| [v[0] * unit, v[1] * unit, v[2] * unit, dot(v, offset) + more];
        let rows = [row(x, 0.0), row(y, 0.0), row(scale(f, a), b), row(f, 0.0)];
        std::array::from_fn(|n| rows[n / 4][n % 4])
    }
    /// What is in the picture is in front of all of these: `x a + y b + z c + d` is
    /// at least 0.
    pub fn planes(&self) -> [[f32; 4]; 5] {
        let [x, y, f] = self.axes;
        [f, sub(f, x), sub(f, scale(x, -1.0)), sub(f, y), sub(f, scale(y, -1.0))].map(|n| [n[0], n[1], n[2], -dot(n, self.eye)])
    }
}
