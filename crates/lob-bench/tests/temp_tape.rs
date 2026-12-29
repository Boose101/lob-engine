//! The temporary tapes of the benchmarks leave nothing behind.

use std::path::PathBuf;

use lob_bench::temp_tape::{map_new_tape, PrivatePath};
use lob_feed::{LobRecord, TapeMeta};

#[test]
fn a_mapped_tape_outlives_its_file() {
    let tape = map_new_tape(TapeMeta::default(), |writer| {
        for order_id in 1..=1_000 {
            let mut record = LobRecord::default();
            record.order_id = order_id;
            record.qty = 1;
            writer.write_record(&record)?;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(tape.len(), 1_000);
    assert!(tape.iter().all(|event| event.is_ok()));
    let error = map_new_tape(TapeMeta::default(), |_| Err("stop".into()));
    assert_eq!(error.unwrap_err().to_string(), "stop");
}

#[test]
fn the_directory_is_private_and_removed_even_after_a_panic() {
    let mut dir = PathBuf::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let private = PrivatePath::new().unwrap();
        dir = private.path().parent().unwrap().to_owned();
        std::fs::write(private.path(), b"unfinished").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0);
        }
        assert_ne!(PrivatePath::new().unwrap().path(), private.path());
        panic!("on purpose");
    }));
    assert!(result.is_err());
    assert!(dir.is_absolute() && !dir.exists());
}
