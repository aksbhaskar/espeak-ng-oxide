use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use espeak_ng::phoneme::PhonemeData;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/espeak-ng-data");

fn data_dir(case: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(case)
        .join("espeak-ng-data");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for file in ["phontab", "phonindex", "phondata", "intonations", "en_dict"] {
        fs::copy(Path::new(DATA).join(file), dir.join(file)).unwrap();
    }
    dir
}

fn load_error(dir: &Path, file: &str) {
    let err = PhonemeData::load(dir)
        .err()
        .expect("corrupt data should not load");
    assert!(err.to_string().contains(file), "{err}");
}

#[test]
fn load_ph_data_reports_empty_phondata_from_the_cli() {
    // LoadPhData() propagates ReadPhFile()'s empty-file error.
    let dir = data_dir("empty_acoustic_blob");
    let root = dir.parent().unwrap();
    let synth = || {
        Command::new(env!("CARGO_BIN_EXE_espeak-ng-rs"))
            .arg("--path")
            .arg(root)
            .args(["--stdout", "hello"])
            .output()
            .unwrap()
    };
    let valid = synth();
    assert!(valid.status.success(), "{:?}", valid.stderr);
    assert!(valid.stdout.len() > 44);

    fs::write(dir.join("phondata"), []).unwrap();
    let corrupt = synth();
    let err = String::from_utf8_lossy(&corrupt.stderr);
    assert!(!corrupt.status.success(), "empty phondata was accepted");
    assert!(err.contains("phondata"), "{err}");
}

#[test]
fn load_ph_data_names_the_bad_file() {
    type Mutation = (&'static str, &'static str, fn(&mut Vec<u8>));
    let cases: [Mutation; 6] = [
        (
            "truncated_acoustic_record",
            "phondata",
            |data: &mut Vec<u8>| {
                data.truncate(data.len() - 4);
            },
        ),
        (
            "unsupported_sample_rate",
            "phondata",
            |data: &mut Vec<u8>| {
                data[4..8].copy_from_slice(&0u32.to_le_bytes());
            },
        ),
        (
            "truncated_instruction",
            "phonindex",
            |data: &mut Vec<u8>| {
                data.pop();
            },
        ),
        (
            "mismatched_index_version",
            "phonindex",
            |data: &mut Vec<u8>| {
                data[0] ^= 1;
            },
        ),
        ("truncated_tune", "intonations", |data: &mut Vec<u8>| {
            data.pop();
        }),
        ("truncated_table_header", "phontab", |data: &mut Vec<u8>| {
            data.truncate(1);
        }),
    ];
    for (case, file, modify) in cases {
        let dir = data_dir(case);
        let path = dir.join(file);
        let mut data = fs::read(&path).unwrap();
        modify(&mut data);
        fs::write(&path, data).unwrap();
        load_error(&dir, file);
    }
}

#[test]
fn read_ph_file_does_not_treat_unreadable_phondata_as_missing() {
    let dir = data_dir("unreadable_acoustic_blob");
    let path = dir.join("phondata");
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    load_error(&dir, "phondata");
}

#[test]
fn load_ph_data_rejects_a_recursive_call() {
    let dir = data_dir("recursive_call");
    let path = dir.join("phonindex");
    let mut index = fs::read(&path).unwrap();
    index[4..8].copy_from_slice(&[0x00, 0x91, 2, 0]);
    fs::write(path, index).unwrap();
    load_error(&dir, "phonindex");
}

#[test]
fn load_ph_data_rejects_a_tiny_waveform() {
    let dir = data_dir("tiny_waveform");
    let path = dir.join("phondata");
    let mut data = fs::read(&path).unwrap();
    data[8..10].copy_from_slice(&3u16.to_le_bytes());
    fs::write(path, data).unwrap();
    load_error(&dir, "phondata");
}
