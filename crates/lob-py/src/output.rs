//! Writing tape files.

use std::fs::{self, File};
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::errors::JobError;

/// Deletes the file unless it has been renamed.
struct Temporary {
    path: PathBuf,
    renamed: bool,
}

impl Drop for Temporary {
    fn drop(&mut self) {
        if !self.renamed {
            // Best effort: the error that got us here matters more.
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Lets `write` fill a new file next to `path`, then renames it to `path`.
///
/// A tape that is being replayed must never change. Replacing the directory
/// entry leaves the old contents alone for whoever has them mapped or is still
/// reading them, and a failure leaves an existing file as it was. Whatever `write`
/// had written by then is deleted.
pub(crate) fn replace_file<T>(
    path: &Path,
    write: impl FnOnce(BufWriter<File>) -> Result<T, JobError>,
) -> Result<T, JobError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);

    let invalid = |what| io::Error::new(io::ErrorKind::InvalidInput, what);
    let name = path
        .file_name()
        .ok_or_else(|| invalid("output path has no file name"))?;
    // Renaming over a device or a pipe would destroy it.
    if fs::metadata(path).is_ok_and(|existing| !existing.is_file()) {
        return Err(invalid("output path exists and is not a regular file").into());
    }
    let unique = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut temporary_name = std::ffi::OsString::from(".");
    temporary_name.push(name);
    temporary_name.push(format!(".{}-{unique}.tmp", std::process::id()));
    let target = path.with_file_name(temporary_name);

    let file = File::options().write(true).create_new(true).open(&target)?;
    let mut temporary = Temporary {
        path: target,
        renamed: false,
    };
    let result = write(BufWriter::with_capacity(1 << 20, file))?;
    fs::rename(&temporary.path, path)?;
    temporary.renamed = true;
    Ok(result)
}
