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
