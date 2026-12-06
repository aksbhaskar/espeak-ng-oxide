//! Malformed-data hardening for the dictionary, phoneme and sound-icon loaders:
//! none of these inputs may panic, and the sound-icon splitter keeps SSML tags whole.

use std::path::PathBuf;

mod repo_data;

use espeak_ng::dictionary::lookup::{lookup, LookupCtx};
use espeak_ng::dictionary::rules::{
    clear_uncovered_brackets, trace_begin, trace_take, trace_word, translate_rules,
    while_spelling_characters, without_bracket_recording, word_hit_uncovered_bracket, TraceEvent,
};
use espeak_ng::dictionary::{
    hash_word, transpose_alphabet, Dictionary, TransposeConfig, N_HASH_DICT, RULE_CONDITION,
    RULE_GROUP_START, RULE_PHONEMES,
};
use espeak_ng::phoneme::table::compile_phontab;
use espeak_ng::phoneme::{PhonemeData, PhonemeTab, PhonemeTabList, PHON_SWITCH};
use espeak_ng::soundicon::{decode_wav_mono16, split_pieces, Piece, SoundIconTable};
use espeak_ng::Error;

fn dict_with_rules(rules: &[u8]) -> Vec<u8> {
    let rules_offset = 8 + N_HASH_DICT;
    let mut data = Vec::new();
    data.extend_from_slice(&(N_HASH_DICT as u32).to_le_bytes());
    data.extend_from_slice(&(rules_offset as u32).to_le_bytes());
    data.extend(std::iter::repeat_n(0u8, N_HASH_DICT));
    data.extend_from_slice(rules);
    data
}

/// A dictionary holding one word whose entry carries `tail` after the phoneme
/// string (flag bytes, and for multi-word entries the following words).
fn dict_with_entry(word: &str, tail: &[u8]) -> Vec<u8> {
    let t = transpose_alphabet(word, &TransposeConfig::for_lang("xx"));
    let mut hash_buf = t.bytes.clone();
    if t.bytes.len() < word.len() {
        hash_buf.extend_from_slice(&word.as_bytes()[t.bytes.len()..]);
    }
    let bucket = hash_word(&hash_buf);
    let mut entry = vec![0, t.wlen];
    entry.extend_from_slice(&t.bytes);
    entry.extend_from_slice(b"x\0");
    entry.extend_from_slice(tail);
    entry[0] = entry.len() as u8;

    let mut data = Vec::new();
    data.extend_from_slice(&(N_HASH_DICT as u32).to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes());
    for h in 0..N_HASH_DICT {
        if h == bucket {
            data.extend_from_slice(&entry);
        }
        data.push(0);
    }
    let rules_offset = data.len() as u32;
    data[4..8].copy_from_slice(&rules_offset.to_le_bytes());
    data.push(0);
    data
}

// ── dictionary/file.rs ──────────────────────────────────────────────────────

#[test]
fn rule_group_name_without_terminator_is_invalid_data() {
    let data = dict_with_rules(&[RULE_GROUP_START, b'a']);
    assert!(matches!(
        Dictionary::from_bytes("xx", data),
        Err(Error::InvalidData(_))
    ));
}

#[test]
fn rule_group_name_terminated_at_the_last_byte_stays_valid() {
    let data = dict_with_rules(&[RULE_GROUP_START, b'a', 0]);
    let dict = Dictionary::from_bytes("xx", data).expect("terminated name is valid");
    assert_eq!(dict.group1(b'a'), Some(&[][..]));
}

// ── dictionary/lookup.rs ────────────────────────────────────────────────────

fn flags_of(tail: &[u8], ctx: &LookupCtx) -> Option<(u32, u32)> {
    let dict = Dictionary::from_bytes("xx", dict_with_entry("ab", tail)).unwrap();
    lookup(&dict, "ab", ctx).map(|r| (r.flags1.0, r.flags2.0))
}

// C shifts an `int`, and x86-64 keeps five bits of the count: flag 167 tests bit 3.
#[test]
fn negated_condition_flags_past_31_wrap_to_five_bits() {
    let only = |bit: u32| LookupCtx {
        dict_condition: 1 << bit,
        ..LookupCtx::default()
    };
    assert!(flags_of(&[132 + 35], &only(3)).is_none());
    assert!(flags_of(&[132 + 35], &only(4)).is_some());
    assert!(flags_of(&[255], &only(27)).is_none());
    assert!(flags_of(&[255], &only(26)).is_some());
}

#[test]
fn negative_condition_flags_below_32_still_select_their_bit() {
    let ctx = LookupCtx {
        dict_condition: 1 << 3,
        ..LookupCtx::default()
    };
    assert!(flags_of(&[132 + 3], &ctx).is_none());
    assert!(flags_of(&[132 + 4], &ctx).is_some());
}

#[test]
fn flag_64_does_not_panic_and_sets_no_flag() {
    let (_, f2) = flags_of(&[64], &LookupCtx::default()).expect("entry matches");
    assert_eq!(f2, 0);
}

#[test]
fn flag_63_sets_the_top_bit_of_the_second_word() {
    let (_, f2) = flags_of(&[63], &LookupCtx::default()).unwrap();
    assert_eq!(f2, 1 << 31);
}

// ── dictionary/rules.rs ─────────────────────────────────────────────────────

/// The phonemes of `word` under a dictionary whose only group is the default one.
fn default_group_phonemes(lang: &str, rules: &[u8], word: &[u8], dict_condition: u32) -> Vec<u8> {
    let mut group = vec![RULE_GROUP_START, 0];
    group.extend_from_slice(rules);
    let dict = Dictionary::from_bytes(lang, dict_with_rules(&group)).unwrap();
    let (mut vowels, mut stressed) = (0, 0);
    let result = translate_rules(
        &dict,
        word,
        1,
        0,
        0,
        &[0u8; 256],
        dict_condition,
        &mut vowels,
        &mut stressed,
    );
    result
        .phonemes
        .strip_suffix(&[0])
        .unwrap_or(&result.phonemes)
        .to_vec()
}

// The truncated two-letter rule fails, so each `a` takes the one-letter rule.
#[test]
fn a_rule_condition_without_operand_fails_its_rule() {
    let rules = [b'a', RULE_PHONEMES, b'y', 0, b'a', b'a', RULE_CONDITION];
    assert_eq!(default_group_phonemes("xx", &rules, b" aa ", 0), b"yy");
}

#[test]
fn rule_phonemes_at_end_of_data_match_with_no_phonemes() {
    let rules = [b'a', RULE_PHONEMES, b'y', 0, b'a', b'a', RULE_PHONEMES];
    assert_eq!(default_group_phonemes("xx", &rules, b" aa ", 0), b"");
}

// C shifts a 64-bit `long` over the sign-extended `int` condition word, and x86-64 keeps
// six bits of the count.
#[test]
fn rule_condition_numbers_select_bits_as_c_does() {
    let phonemes = |number: u8, dict_condition: u32| {
        let rule = [b'a', RULE_CONDITION, number, RULE_PHONEMES, b'x', 0];
        default_group_phonemes("xx", &rule, b" a ", dict_condition)
    };
    assert_eq!(phonemes(3, 1 << 3), b"x");
    assert_eq!(phonemes(3, 0), b"");
    assert_eq!(phonemes(35, 0), b"x");
    assert_eq!(phonemes(35, 1 << 3), b"");
    assert_eq!(phonemes(67, 1 << 3), b"x");
    assert_eq!(phonemes(200, 1 << 8), b"x");
    assert_eq!(phonemes(67, 1 << 31), b"");
    assert_eq!(phonemes(99, 1 << 3), b"");
}

// ── phoneme/load.rs ─────────────────────────────────────────────────────────

fn phoneme_dir(tag: &str, tables: &[PhonemeTabList]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("espeak_cr1_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("phontab"), compile_phontab(tables).unwrap()).unwrap();
    std::fs::write(
        dir.join("phonindex"),
        espeak_ng::phoneme::VERSION_PHDATA.to_le_bytes(),
    )
    .unwrap();
    std::fs::write(dir.join("intonations"), [0; 68]).unwrap();
    dir
}

fn table(name: &str, includes: u8, codes: &[u8]) -> PhonemeTabList {
    let phonemes: Vec<PhonemeTab> = codes
        .iter()
        .map(|&code| PhonemeTab {
            mnemonic: PhonemeTab::pack_mnemonic(&format!("p{code}")),
            code,
            ..PhonemeTab::default()
        })
        .collect();
    PhonemeTabList {
        name: name.into(),
        n_phonemes: phonemes.len(),
        phonemes,
        includes,
    }
}

fn load(tag: &str, tables: &[PhonemeTabList]) -> PhonemeData {
    PhonemeData::load(&phoneme_dir(tag, tables)).unwrap()
}

#[cfg(target_pointer_width = "64")]
#[test]
fn select_table_rejects_an_index_that_truncates_to_the_current_one() {
    let mut data = load("trunc", &[table("a", 0, &[1])]);
    data.select_table(0).unwrap();
    assert!(data.select_table(1usize << 32).is_err());
}

#[test]
fn inherited_table_index_out_of_range_is_invalid_data() {
    let mut data = load("range", &[table("a", 2, &[1])]);
    assert!(matches!(data.select_table(0), Err(Error::InvalidData(_))));
}

#[test]
fn self_inheriting_table_is_invalid_data() {
    let mut data = load("self", &[table("a", 1, &[1])]);
    assert!(matches!(data.select_table(0), Err(Error::InvalidData(_))));
}

#[test]
fn mutually_inheriting_tables_are_invalid_data() {
    let mut data = load("cycle", &[table("a", 2, &[1]), table("b", 1, &[2])]);
    assert!(matches!(data.select_table(0), Err(Error::InvalidData(_))));
    assert!(matches!(data.select_table(1), Err(Error::InvalidData(_))));
}

#[test]
fn valid_parent_overlays_are_kept() {
    let mut data = load(
        "overlay",
        &[table("base", 0, &[1, 2]), table("child", 1, &[2, 3])],
    );
    data.select_table(1).unwrap();
    assert!(data.get(1).is_some() && data.get(2).is_some() && data.get(3).is_some());
    assert_eq!(
        data.get(2).map(|p| p.mnemonic),
        Some(PhonemeTab::pack_mnemonic("p2"))
    );
}

#[test]
fn a_failed_selection_leaves_the_previous_table_active() {
    let mut data = load(
        "keep",
        &[
            table("a", 0, &[1]),
            table("b", 1, &[2]),
            table("c", 3, &[4]),
        ],
    );
    data.select_table(1).unwrap();
    assert!(data.select_table(2).is_err());
    assert!(data.get(1).is_some() && data.get(2).is_some());
}

#[test]
fn lookups_survive_public_table_mutation_after_selection() {
    let mut data = load("mutate", &[table("a", 0, &[1, 2])]);
    data.select_table(0).unwrap();
    data.tables[0].phonemes.clear();
    assert!(data.get(1).is_none());
    assert_eq!(data.phoneme_code(PhonemeTab::pack_mnemonic("p1")), 0);
    data.tables.clear();
    assert!(data.get(2).is_none());
}

#[test]
fn phondata_at_past_the_end_is_empty() {
    let data = load("phondata", &[table("a", 0, &[1])]);
    assert!(data.phondata_at(5).is_empty());
    assert!(data.phondata_at(usize::MAX).is_empty());
}

// ── phoneme/table.rs ────────────────────────────────────────────────────────

#[test]
fn compile_phontab_rejects_a_table_with_256_phonemes() {
    let codes: Vec<u8> = (0..=255).collect();
    assert!(matches!(
        compile_phontab(&[table("a", 0, &codes)]),
        Err(Error::InvalidData(_))
    ));
}

#[test]
fn compile_phontab_rejects_256_tables() {
    let tables: Vec<PhonemeTabList> = (0..256).map(|i| table(&format!("t{i}"), 0, &[1])).collect();
    assert!(matches!(
        compile_phontab(&tables),
        Err(Error::InvalidData(_))
    ));
}

#[test]
fn compile_phontab_keeps_255_phonemes_and_255_tables_valid() {
    let codes: Vec<u8> = (1..=255).collect();
    let bytes = compile_phontab(&[table("a", 0, &codes)]).unwrap();
    let parsed = espeak_ng::phoneme::load::parse_phontab(&bytes).unwrap();
    assert_eq!(parsed[0].phonemes.len(), 255);
    let tables: Vec<PhonemeTabList> = (0..255).map(|i| table(&format!("t{i}"), 0, &[1])).collect();
    let parsed =
        espeak_ng::phoneme::load::parse_phontab(&compile_phontab(&tables).unwrap()).unwrap();
    assert_eq!(parsed.len(), 255);
}

// ── soundicon ───────────────────────────────────────────────────────────────

fn wav_header_with_fmt(declared: u32, af: u16, body: &[u8]) -> Vec<u8> {
    let mut v = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    v.extend_from_slice(&declared.to_le_bytes());
    v.extend_from_slice(&af.to_le_bytes());
    v.extend_from_slice(body);
    v
}

#[test]
fn fmt_chunk_with_no_body_is_an_error_not_a_panic() {
    let bytes = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
    assert_eq!(bytes.len(), 20);
    assert!(decode_wav_mono16(&bytes, 22_050).is_err());
}

#[test]
fn fmt_chunk_shorter_than_declared_is_an_error_not_a_panic() {
    assert!(decode_wav_mono16(&wav_header_with_fmt(16, 1, &[0; 6]), 22_050).is_err());
}

#[test]
fn truncated_extensible_fmt_chunk_is_an_error_not_a_panic() {
    let bytes = wav_header_with_fmt(40, 0xFFFE, &[0u8; 14]);
    assert!(decode_wav_mono16(&bytes, 22_050).is_err());
}

fn pcm_wav(samples: &[i16]) -> Vec<u8> {
    let mut v = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&22_050u32.to_le_bytes());
    v.extend_from_slice(&44_100u32.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&((samples.len() * 2) as u32).to_le_bytes());
    for s in samples {
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

#[test]
fn complete_pcm_fmt_chunk_still_decodes() {
    assert_eq!(
        decode_wav_mono16(&pcm_wav(&[100; 8]), 22_050)
            .unwrap()
            .len(),
        8
    );
}

fn table_with_icon(c: char) -> (SoundIconTable, usize, PathBuf) {
    let dir = std::env::temp_dir();
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("espeak_cr1_icon_{}_{n}.wav", std::process::id()));
    std::fs::write(&path, pcm_wav(&[300; 20])).unwrap();
    let mut table = SoundIconTable::new(22_050);
    let idx = table.register_punct(c, &path, &dir).unwrap();
    (table, idx, dir)
}

#[test]
fn markup_audio_tag_keeps_its_src_whole() {
    let (mut table, idx, dir) = table_with_icon('.');
    let text = r#"<audio src="bell.wav"/>"#;
    assert_eq!(
        split_pieces(text, &mut table, &dir, true),
        vec![Piece::Text(text.into())]
    );
    let around = format!("a.{text}b.");
    assert_eq!(
        split_pieces(&around, &mut table, &dir, true),
        vec![
            Piece::Text("a".into()),
            Piece::Icon(idx),
            Piece::Text(format!("{text}b")),
            Piece::Icon(idx),
        ]
    );
}

#[test]
fn plain_text_still_splits_inside_angle_brackets() {
    let (mut table, idx, dir) = table_with_icon('.');
    assert_eq!(
        split_pieces("<a.b>", &mut table, &dir, false),
        vec![
            Piece::Text("<a".into()),
            Piece::Icon(idx),
            Piece::Text("b>".into())
        ]
    );
}

#[test]
fn markup_less_than_sign_that_opens_no_tag_still_splits() {
    let (mut table, idx, dir) = table_with_icon('.');
    assert_eq!(
        split_pieces("1 < 2.", &mut table, &dir, true),
        vec![Piece::Text("1 < 2".into()), Piece::Icon(idx)]
    );
}

// ── thread-local state survives an unwinding callback ───────────────────────

fn assert_panics(f: impl FnOnce()) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
}

// C switches a non-Latin voice to English for a Latin letter with no rule, except while spelling.
#[test]
fn spelling_state_is_restored_when_the_callback_panics() {
    let latin_letter = || default_group_phonemes("ru", &[], b" h ", 0);
    let to_english = [PHON_SWITCH, b'e', b'n'];
    assert!(!while_spelling_characters(latin_letter).starts_with(&to_english));
    assert_panics(|| while_spelling_characters(|| panic!("boom")));
    assert!(latin_letter().starts_with(&to_english));
}

#[test]
fn bracket_recording_and_the_trace_resume_when_the_callback_panics() {
    clear_uncovered_brackets();
    trace_begin();
    assert_panics(|| without_bracket_recording(|| panic!("boom")));
    trace_word("after");
    let events = trace_take();
    assert!(matches!(events.as_slice(), [TraceEvent::Word(word)] if word == "after"));
    default_group_phonemes("xx", &[], b" ( ", 0);
    assert!(word_hit_uncovered_bracket("("));
}

#[test]
fn ipa_separator_equal_to_an_internal_layout_mark_is_written() {
    if repo_data::load(|dir| std::fs::metadata(dir.join("en_dict"))).is_none() {
        return;
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_espeak_cli"))
        .args(["-v", "en", "-q", "--ipa", "--sep=\u{e000}", "see you"])
        .output()
        .expect("run");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains('\u{e000}'), "separator dropped: {text:?}");
}
