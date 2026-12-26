//! ETC1 encoder: Khronos OES_compressed_ETC1_RGB8_texture. Offline, on the
//! host; every codeword is tried around the average colour of each half block.
const TABLES: [[i32; 4]; 8] =
    [[2, 8, -2, -8], [5, 17, -5, -17], [9, 29, -9, -29], [13, 42, -13, -42], [18, 60, -18, -60], [24, 80, -24, -80], [33, 106, -33, -106], [47, 183, -47, -183]];

type Rgb = [i32; 3];

/// The error of the best table for eight pixels around `base`, that table and
/// each pixel's modifier.
fn fit(base: Rgb, pixels: &[Rgb; 8]) -> (i32, usize, [u8; 8]) {
    let mut best = (i32::MAX, 0, [0; 8]);
    for (t, table) in TABLES.iter().enumerate() {
        let colours = table.map(|m| base.map(|c| (c + m).clamp(0, 255)));
        let mut total = 0;
        let mut picks = [0; 8];
        for (pixel, pick) in pixels.iter().zip(&mut picks) {
            let (error, m) = (0..4)
                .map(|m| {
                    let d = [0, 1, 2].map(|c| colours[m][c] - pixel[c]);
                    (3 * d[0] * d[0] + 6 * d[1] * d[1] + d[2] * d[2], m)
                })
                .min()
                .unwrap();
            total += error;
            *pick = m as u8;
        }
        if total < best.0 {
            best = (total, t, picks);
        }
    }
    best
}

fn widen5(c: i32) -> i32 {
    c << 3 | c >> 2
}
fn widen4(c: i32) -> i32 {
    c << 4 | c
}

/// `block` is 16 pixels in rows, top first.
pub fn encode(block: &[Rgb; 16]) -> [u8; 8] {
    let mut best = (i32::MAX, 0u64);
    for flip in 0..2 {
        // Not flipped: two 2x4 halves side by side; flipped: two 4x2 halves.
        let place = |half: usize, i: usize| if flip == 0 { (i / 4 + half * 2, i % 4) } else { (i % 4, i / 4 + half * 2) };
        let halves: [[Rgb; 8]; 2] = std::array::from_fn(|half| std::array::from_fn(|i| { let (x, y) = place(half, i); block[y * 4 + x] }));
        let mean = halves.map(|h| [0, 1, 2].map(|c| h.iter().map(|p| p[c]).sum::<i32>() as f32 / 8.0));
        for differential in [true, false] {
            // A few bases near the average for each half.
            let levels = if differential { 31.0 } else { 15.0 };
            let candidates = mean.map(|m| {
                let mut list: Vec<([i32; 3], i32, usize, [u8; 8])> = Vec::new();
                for offset in [0.0f32, -0.5, 0.5, -1.0, 1.0] {
                    let q = m.map(|c| ((c * levels / 255.0 + offset).round() as i32).clamp(0, levels as i32));
                    if !list.iter().any(|l| l.0 == q) {
                        list.push((q, 0, 0, [0; 8]));
                    }
                }
                list
            });
            let mut candidates = candidates;
            for (half, list) in candidates.iter_mut().enumerate() {
                for l in list {
                    let base = l.0.map(|c| if differential { widen5(c) } else { widen4(c) });
                    (l.1, l.2, l.3) = fit(base, &halves[half]);
                }
            }
            for a in &candidates[0] {
                for b in &candidates[1] {
                    let error = a.1 + b.1;
                    if error >= best.0 {
                        continue;
                    }
                    let delta = [0, 1, 2].map(|c| b.0[c] - a.0[c]);
                    if differential && delta.iter().any(|d| !(-4..=3).contains(d)) {
                        continue;
                    }
                    let mut word = 0u64;
                    for c in 0..3 {
                        let shift = 56 - 8 * c;
                        let byte = if differential { a.0[c] << 3 | (delta[c] & 7) } else { a.0[c] << 4 | b.0[c] };
                        word |= (byte as u64) << shift;
                    }
                    word |= (a.2 as u64) << 37 | (b.2 as u64) << 34 | (differential as u64) << 33 | (flip as u64) << 32;
                    for (half, picks) in [a.3, b.3].iter().enumerate() {
                        for (i, &m) in picks.iter().enumerate() {
                            let (x, y) = place(half, i);
                            let bit = x * 4 + y;
                            word |= ((m >> 1) as u64) << (16 + bit) | ((m & 1) as u64) << bit;
                        }
                    }
                    best = (error, word);
                }
            }
        }
    }
    best.1.to_be_bytes()
}

pub fn decode(bytes: [u8; 8]) -> [Rgb; 16] {
    let word = u64::from_be_bytes(bytes);
    let (flip, differential) = (word >> 32 & 1 == 1, word >> 33 & 1 == 1);
    let tables = [(word >> 37 & 7) as usize, (word >> 34 & 7) as usize];
    let base: [Rgb; 2] = {
        let byte = [56, 48, 40].map(|s| (word >> s & 255) as i32);
        if differential {
            let a = byte.map(|b| b >> 3);
            let b = std::array::from_fn(|c| a[c] + ((byte[c] & 7) << 29 >> 29));
            [a.map(widen5), b.map(widen5)]
        } else {
            [byte.map(|b| widen4(b >> 4)), byte.map(|b| widen4(b & 15))]
        }
    };
    std::array::from_fn(|n| {
        let (x, y) = (n % 4, n / 4);
        let half = if flip { y / 2 } else { x / 2 };
        let bit = x * 4 + y;
        let m = ((word >> (16 + bit) & 1) << 1 | word >> bit & 1) as usize;
        base[half].map(|c| (c + TABLES[tables[half]][m]).clamp(0, 255))
    })
}

/// A whole level of rgba8888; sizes below four repeat the edge.
pub fn level(size: [usize; 2], rgba: &[u8]) -> Vec<u8> {
    let [w, h] = size;
    let blocks = [w.div_ceil(4), h.div_ceil(4)];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut out = vec![0; blocks[0] * blocks[1] * 8];
    let rows = blocks[1].div_ceil(threads);
    std::thread::scope(|scope| {
        for (n, part) in out.chunks_mut(rows * blocks[0] * 8).enumerate() {
            scope.spawn(move || {
                for (i, bytes) in part.chunks_exact_mut(8).enumerate() {
                    let (bx, by) = (i % blocks[0], i / blocks[0] + n * rows);
                    let block = std::array::from_fn(|k| {
                        let at = ((by * 4 + k / 4).min(h - 1) * w + (bx * 4 + k % 4).min(w - 1)) * 4;
                        [0, 1, 2].map(|c| rgba[at + c] as i32)
                    });
                    bytes.copy_from_slice(&encode(&block));
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blocks_come_back_close() {
        // A ramp with a hue shift; ETC1 holds brightness ramps well.
        let block: [Rgb; 16] = std::array::from_fn(|n| { let v = 40 + 9 * (n % 4 + n / 4) as i32; [v + 20, v, v - 15] });
        let back = decode(encode(&block));
        for (a, b) in block.iter().zip(back) {
            assert!((0..3).all(|c| (a[c] - b[c]).abs() <= 9), "{a:?} {b:?}");
        }
        assert!(decode(encode(&[[200, 30, 90]; 16])).iter().all(|p| (0..3).all(|c| (p[c] - [200, 30, 90][c]).abs() <= 5)));
    }
}
