//! Taps on the panel, from the kernel's event device.
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    os::unix::fs::OpenOptionsExt,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const EV_KEY: u16 = 1;
const BTN_TOUCH: u16 = 0x14a;
const ABS_MT_POSITION_X: u32 = 0x35;
/// A contact that lasts this long is a hold.
const HOLD: Duration = Duration::from_millis(900);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Touch {
    Tap,
    Hold,
}
pub struct Panel {
    file: File,
    down: Option<Instant>,
}
impl Panel {
    /// The first event device with multi-touch positions.
    pub fn open() -> Option<Self> {
        let named = |n: u32| format!("/sys/class/input/event{n}/device/capabilities/abs");
        let n = (0..32).find(|&n| {
            let bits = fs::read_to_string(named(n)).unwrap_or_default();
            u64::from_str_radix(bits.split_whitespace().last().unwrap_or("0"), 16).unwrap_or(0) >> ABS_MT_POSITION_X & 1 == 1
        })?;
        let file = OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(format!("/dev/input/event{n}")).ok()?;
        Some(Self { file, down: None })
    }
    /// What happened since the last call.
    pub fn read(&mut self) -> Option<Touch> {
        let mut found = None;
        let mut event = [0u8; 24];
        while matches!(self.file.read(&mut event), Ok(24)) {
            let [kind, code] = [16, 18].map(|n| u16::from_le_bytes([event[n], event[n + 1]]));
            if kind == EV_KEY && code == BTN_TOUCH {
                if event[20] != 0 {
                    self.down = Some(Instant::now());
                } else if self.down.take().is_some() {
                    found = Some(Touch::Tap);
                }
            }
        }
        if self.down.is_some_and(|at| at.elapsed() > HOLD) {
            self.down = None;
            found = Some(Touch::Hold);
        }
        found
    }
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
pub struct Fingers {
    file: File,
    /// By slot: whether it is down, and where, in 0..1 of the panel.
    slots: [(bool, [f32; 2]); 10],
    slot: usize,
    most: [f32; 2],
    turn: f32,
    /// Since when the one finger rests, and where it came down.
    rest: Option<(Instant, [f32; 2])>,
}
impl Fingers {
    pub fn open(_size: [u32; 2], turn: f32) -> Option<Self> {
        let panel = Panel::open()?;
        // input_absinfo: value, minimum, maximum, fuzz, flat, resolution.
        let most = [ABS_MT_POSITION_X, ABS_MT_POSITION_X + 1].map(|axis| {
            let mut info = [0i32; 6];
            // _IOR('E', 0x40 + axis, struct input_absinfo)
            let request = (2u64 << 30) | (24 << 16) | (0x45 << 8) | (0x40 + axis as u64);
            let ok = unsafe { libc::ioctl(std::os::fd::AsRawFd::as_raw_fd(&panel.file), request as _, info.as_mut_ptr()) } >= 0;
            if ok && info[2] > 0 { info[2] as f32 } else { 4095.0 }
        });
        Some(Self { file: panel.file, slots: [(false, [0.0; 2]); 10], slot: 0, most, turn, rest: None })
    }
    pub fn read(&mut self) -> Vec<f32> {
        let mut event = [0u8; 24];
        while matches!(self.file.read(&mut event), Ok(24)) {
            let [kind, code] = [16, 18].map(|n| u16::from_le_bytes([event[n], event[n + 1]]));
            let value = i32::from_le_bytes(event[20..].try_into().unwrap());
            if kind != 3 {
                continue;
            }
            let slot = &mut self.slots[self.slot.min(9)];
            match code as u32 {
                0x2f => self.slot = value.max(0) as usize,
                0x39 => slot.0 = value >= 0,
                ABS_MT_POSITION_X => slot.1[0] = value as f32 / self.most[0],
                0x36 => slot.1[1] = value as f32 / self.most[1],
                _ => {}
            }
        }
        // The panel's right edge is the picture's top when `turn` is 1.
        let turn = self.turn;
        let place = |[x, y]: [f32; 2]| if turn > 0.0 { [y, 1.0 - x] } else if turn < 0.0 { [1.0 - y, x] } else { [x, y] };
        let down: Vec<[f32; 2]> = self.slots.iter().filter(|s| s.0).map(|s| place(s.1)).collect();
        self.rest = match (down.len(), self.rest) {
            (1, Some((at, from))) if (down[0][0] - from[0]).abs() + (down[0][1] - from[1]).abs() < 0.03 => Some((at, from)),
            (1, None) => Some((Instant::now(), down[0])),
            // A finger that moved is not resting, until it lifts.
            (1, Some(_)) => Some((Instant::now() + HOLD * 1000, [9.0; 2])),
            _ => None,
        };
        down.concat()
    }
    /// A finger has rested in one place for a second and a half.
    pub fn held(&self) -> bool {
        self.rest.is_some_and(|(at, _)| at.elapsed() > Duration::from_millis(1500))
    }
}
