//! `replay <script>`: plays a game's recording in this program's own script
//! engine, on this machine's own processor, and prints what it says of the
//! game's state. The script is `replay.iife.js` of ThreeRT's
//! `console/state/replay.ts`, which compares the lines with what other engines
//! made of the same recording. Nothing here knows a game.
use rquickjs::{CatchResultExt, Context, Function, Object, Persistent, Runtime};
use std::{cell::RefCell, io, rc::Rc, time::Instant};

pub fn run(args: &[String]) -> io::Result<()> {
    let path = args.first().ok_or_else(|| io::Error::other("replay <script>"))?;
    let (over, lines) = play(&std::fs::read_to_string(path)?, |line| println!("{line}"))?;
    eprintln!("{lines} lines, {:.1} s", over);
    Ok(())
}
fn fault(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(format!("the replay: {error}"))
}
/// Until the script says that it is done. Seconds, and how many lines it wrote.
fn play(source: &str, mut show: impl FnMut(&str)) -> io::Result<(f32, usize)> {
    let runtime = Runtime::new().map_err(fault)?;
    let context = Context::full(&runtime).map_err(fault)?;
    let (frame, said) = (Rc::new(RefCell::new(None)), Rc::new(RefCell::new(Vec::<String>::new())));
    context.with(|ctx| {
        let run = || -> rquickjs::Result<()> {
            let host = Object::new(ctx.clone())?;
            let to = frame.clone();
            host.set("frame", Function::new(ctx.clone(), move |f: Persistent<Function<'static>>| *to.borrow_mut() = Some(f))?)?;
            let to = said.clone();
            host.set("log", Function::new(ctx.clone(), move |line: String| to.borrow_mut().push(line))?)?;
            ctx.globals().set("host", host)?;
            ctx.eval(source)
        };
        run().catch(&ctx).map_err(fault)
    })?;
    let step = frame.borrow_mut().take().ok_or_else(|| fault("no frame"))?;
    let (start, mut lines) = (Instant::now(), 0);
    loop {
        context.with(|ctx| step.clone().restore(&ctx).and_then(|f| f.call::<_, ()>(())).catch(&ctx).map_err(fault))?;
        let new = std::mem::take(&mut *said.borrow_mut());
        if new.is_empty() {
            return Err(fault("a step without a word"));
        }
        lines += new.len();
        new.iter().for_each(|line| show(line));
        if new.last().is_some_and(|l| l.starts_with("replayed ")) {
            return Ok((start.elapsed().as_secs_f32(), lines));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_recording_ends_when_it_says_so() {
        let source = "let n = 0; host.frame(() => { host.log('replay ' + n + ' 0 0'); if (++n === 3) host.log('replayed 3 frames'); });";
        let mut all = Vec::new();
        assert_eq!(play(source, |l| all.push(l.to_string())).unwrap().1, 4);
        assert_eq!(all[3], "replayed 3 frames");
        assert!(play("host.frame(() => {})", |_| {}).is_err() && play("throw Error('no')", |_| {}).is_err());
    }
}
