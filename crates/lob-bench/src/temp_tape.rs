//! Memory-mapped temporary tapes for benchmarks and allocation gates.
//!
//! `lob-sim` includes this file in a test of its own, so it uses nothing but the
//! standard library and `lob-feed`.

#![deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]

use std::error::Error;
use std::fs::{self, DirBuilder, File};
use std::io::{self, BufWriter, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use lob_feed::{MmapTapeReader, TapeMeta, TapeWriter};

/// Path of a file in a temporary directory of its own. Dropping this deletes both,
/// also when an error or a panic is the reason.
#[derive(Debug)]
pub struct PrivatePath {
    dir: PathBuf,
    file: PathBuf,
}

impl PrivatePath {
    /// Creates the directory, but not the file. On Unix only the current user can
    /// enter it.
    ///
    /// # Errors
    /// Those of creating a directory.
    pub fn new() -> io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        loop {
            let unique = NEXT.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |time| time.subsec_nanos());
            let name = format!("lob-tape-{}-{unique}-{nanos}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            // Not recursive: fails if anything has that name, be it a link.
            match builder.create(&dir) {
                Ok(()) => {
                    let file = dir.join("tape.lob");
                    return Ok(Self { dir, file });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// Where the file goes.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.file
    }
}

impl Drop for PrivatePath {
    fn drop(&mut self) {
        // Best effort. The file does not exist if creating it is what failed.
        let _ = fs::remove_file(&self.file);
        let _ = fs::remove_dir(&self.dir);
    }
}

/// Lets `write` fill a temporary tape and maps it. The file is gone when this
/// returns, successfully or not; the mapping outlives the directory entry.
///
/// # Errors
/// Those of `write`, of the file system and of the tape.
pub fn map_new_tape(
    meta: TapeMeta,
    write: impl FnOnce(&mut TapeWriter<BufWriter<File>>) -> Result<(), Box<dyn Error>>,
) -> Result<MmapTapeReader, Box<dyn Error>> {
    let private = PrivatePath::new()?;
    // `TapeWriter::create` would also open a file that is there already.
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(private.path())?;
    let mut writer = TapeWriter::new(BufWriter::new(file), meta)?;
    write(&mut writer)?;
    // Closes the only handle that can write to the file.
    drop(writer.finish()?);
    // SAFETY: nothing changes the file from here on. It was created by the call
    // above, not merely opened, in a directory that was itself new and that other
    // users cannot enter, so the path still leads to it and no handle or link of
    // anybody else does. This process has closed its handle and passes the path to
    // nobody. The file is unlinked when `private` is dropped, before the mapping
    // is handed out. What remains are processes of the same user, or of root, that
    // search other programs' private directories in order to modify their files;
    // no program can exclude those.
    let tape = unsafe { MmapTapeReader::open(private.path()) }?;
    Ok(tape)
}
