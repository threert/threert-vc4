//! Fingers on the panel, from the kernel's event device.
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    os::unix::fs::OpenOptionsExt,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const ABS_MT_POSITION_X: u32 = 0x35;

/// The first event device with multi-touch positions.
fn device() -> Option<File> {
    let named = |n: u32| format!("/sys/class/input/event{n}/device/capabilities/abs");
    let n = (0..32).find(|&n| {
        let bits = fs::read_to_string(named(n)).unwrap_or_default();
        u64::from_str_radix(bits.split_whitespace().last().unwrap_or("0"), 16).unwrap_or(0) >> ABS_MT_POSITION_X & 1 == 1
    })?;
    OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(format!("/dev/input/event{n}")).ok()
}

static STOP: AtomicBool = AtomicBool::new(false);
/// Whether the system asked the program to end.
pub fn stopped() -> bool {
    STOP.load(Ordering::Relaxed)
}
/// Lets a frame loop end by itself on SIGTERM and SIGINT, so the GPU is idle
/// when its memory goes back.
pub fn catch_signals() {
    extern "C" fn stop(_: libc::c_int) {
        STOP.store(true, Ordering::Relaxed);
    }
    let handler = stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
    unsafe {
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }
}

/// Every finger on the panel, for an app: x and y in 0..1 of a picture turned
/// as `view.rs` turns it.
#[derive(Clone, Copy, Default)]
struct Finger {
    /// The kernel's number for it, another one each time it comes down.
    id: Option<u32>,
    /// In 0..1 of the panel.
    at: [f32; 2],
    /// It came down since the last frame, there. It is there for one frame, however
    /// far it has moved on: that decides what it came down on.
    began: Option<[f32; 2]>,
    /// The kernel has not said yet where.
    new: bool,
    /// It has lifted, but nobody has seen it yet: a tap shorter than a frame.
    lifted: bool,
}
pub struct Fingers {
    file: File,
    slots: [Finger; 10],
    slot: usize,
    most: [f32; 2],
    turn: f32,
    /// Since when the one finger rests, and where it came down.
    rest: Option<(Instant, [f32; 2])>,
}
impl Fingers {
    pub fn open(turn: f32) -> Option<Self> {
        let file = device()?;
        // input_absinfo: value, minimum, maximum, fuzz, flat, resolution.
        let most = [ABS_MT_POSITION_X, ABS_MT_POSITION_X + 1].map(|axis| {
            let mut info = [0i32; 6];
            // _IOR('E', 0x40 + axis, struct input_absinfo)
            let request = (2u64 << 30) | (24 << 16) | (0x45 << 8) | (0x40 + axis as u64);
            let ok = unsafe { libc::ioctl(std::os::fd::AsRawFd::as_raw_fd(&file), request as _, info.as_mut_ptr()) } >= 0;
            if ok && info[2] > 0 { info[2] as f32 } else { 4095.0 }
        });
        Some(Self { file, slots: [Finger::default(); 10], slot: 0, most, turn, rest: None })
    }
    /// The fingers that are down: the number each has until it lifts, and where.
    pub fn down(&self) -> Vec<(u32, [f32; 2])> {
        // The panel's right edge is the picture's top when `turn` is 1.
        let turn = self.turn;
        let place = |[x, y]: [f32; 2]| if turn > 0.0 { [y, 1.0 - x] } else if turn < 0.0 { [1.0 - y, x] } else { [x, y] };
        self.slots.iter().filter_map(|s| Some((s.id?, place(s.began.unwrap_or(s.at))))).collect()
    }
    /// Takes in what the kernel has reported since the last call.
    pub fn update(&mut self) {
        let before = self.slots.map(|s| s.id);
        for slot in &mut self.slots {
            slot.began = None;
            if std::mem::take(&mut slot.lifted) {
                slot.id = None;
            }
        }
        let mut event = [0u8; 24];
        while matches!(self.file.read(&mut event), Ok(24)) {
            let [kind, code] = [16, 18].map(|n| u16::from_le_bytes([event[n], event[n + 1]]));
            let value = i32::from_le_bytes(event[20..].try_into().unwrap());
            if kind != 3 {
                // The end of a report: all that it says about a finger is there.
                if (kind, code) == (0, 0) {
                    for slot in &mut self.slots {
                        if std::mem::take(&mut slot.new) {
                            slot.began = Some(slot.at);
                        }
                    }
                }
                continue;
            }
            let (seen, slot) = (before[self.slot.min(9)], &mut self.slots[self.slot.min(9)]);
            match code as u32 {
                0x2f => self.slot = value.max(0) as usize,
                0x39 if value >= 0 => (slot.id, slot.lifted, slot.new) = (Some(value as u32), false, true),
                0x39 if slot.id == seen => slot.id = None,
                0x39 => slot.lifted = true,
                ABS_MT_POSITION_X => slot.at[0] = value as f32 / self.most[0],
                0x36 => slot.at[1] = value as f32 / self.most[1],
                _ => {}
            }
        }
        let down: Vec<[f32; 2]> = self.down().into_iter().map(|(_, at)| at).collect();
        self.rest = match (down.len(), self.rest) {
            (1, Some((at, from))) if (down[0][0] - from[0]).abs() + (down[0][1] - from[1]).abs() < 0.03 => Some((at, from)),
            (1, None) => Some((Instant::now(), down[0])),
            // A finger that moved is not resting, until it lifts.
            (1, Some(_)) => Some((Instant::now() + Duration::from_secs(900), [9.0; 2])),
            _ => None,
        };
    }
    /// A finger has rested in one place for a second and a half.
    pub fn held(&self) -> bool {
        self.rest.is_some_and(|(at, _)| at.elapsed() > Duration::from_millis(1500))
    }
}
