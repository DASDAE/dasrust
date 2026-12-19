//! Globs as SQLite's GLOB reads them (`sqlite3_strglob`), so labels and
//! attrs match in every build as the index's SQL matches them: `*` any
//! run, `?` any one character, `[...]` one of a set and `[^...]` one
//! outside it, with ranges (`a-z`) and a `]` first in a set as itself;
//! case-sensitive, by code point. Text ends at its first NUL, as a C
//! string does, and a code point UTF-8 cannot hold (a lone surrogate)
//! reads as U+FFFD.
//!
//! `Glob::unix` reads a pattern as a shell or `fnmatch` does where SQLite
//! does otherwise: `[!...]` is one character outside the set, as `[^...]`
//! is, where SQLite reads it as a set holding `!`. `sqlite` spells such a
//! pattern as SQLite's GLOB reads it alike.
//!
//! A star gives up the match once a later star has been reached, as
//! SQLite's does: the later one, shifting along the rest, covers any shift
//! of the earlier. So a match takes work bounded by the pattern's length
//! times the text's.

/// A glob, read into the steps a match takes.
#[derive(Clone, Debug)]
pub struct Glob {
    steps: Vec<Step>,
}

#[derive(Clone, Debug)]
enum Step {
    /// `*`: any run of characters.
    Star,
    /// `?`: any one character.
    One,
    /// A character, matching itself.
    Char(char),
    /// `[...]`: one character of a set, or one outside it.
    Set {
        outside: bool,
        ranges: Vec<(char, char)>,
    },
    /// A `[` no `]` closes, which matches nothing.
    Open,
}

impl Glob {
    /// The glob a pattern spells, as SQLite reads it.
    pub fn parse(pattern: &str) -> Glob {
        Glob::read(pattern, &['^'])
    }

    /// The glob a pattern spells, `[!...]` read as `[^...]` is.
    pub fn unix(pattern: &str) -> Glob {
        Glob::read(pattern, &['^', '!'])
    }

    /// A pattern's steps, a set put outside by any of `outside` first.
    fn read(pattern: &str, outside: &[char]) -> Glob {
        let mut chars = before_nul(pattern).chars().peekable();
        let mut steps = vec![];
        while let Some(c) = chars.next() {
            steps.push(match c {
                '*' => Step::Star,
                '?' => Step::One,
                '[' => set(&mut chars, outside),
                c => Step::Char(c),
            });
        }
        Glob { steps }
    }

    /// The glob these code points spell.
    pub fn of(points: &[u32]) -> Glob {
        Glob::parse(&text(points.iter().copied()))
    }

    /// Whether the glob matches a string.
    pub fn matches(&self, text: &str) -> bool {
        let text = before_nul(text);
        let (mut p, mut t) = (0, 0);
        // the last star reached: the step after its run, and where in the
        // text its next try starts
        let mut star = None;
        loop {
            match self.steps.get(p) {
                None if t == text.len() => return true,
                None => {}
                Some(Step::Star) => {
                    // a run of stars and `?`s, each `?` taking a character
                    let mut q = p;
                    while let Some(step @ (Step::Star | Step::One)) = self.steps.get(q) {
                        if let Step::One = step {
                            let Some((_, next)) = next(text, t) else {
                                return false;
                            };
                            t = next;
                        }
                        q += 1;
                    }
                    if q == self.steps.len() {
                        return true;
                    }
                    star = Some((q, t));
                }
                Some(step) => {
                    if let Some(next) = next(text, t).filter(|&(c, _)| step.takes(c)) {
                        (p, t) = (p + 1, next.1);
                        continue;
                    }
                }
            }
            // a mismatch: the last star's next try, else no match
            let Some((q, from)) = star else {
                return false;
            };
            match &self.steps[q] {
                // the next place the character is, matched past it
                Step::Char(c) => {
                    let mut at = from;
                    loop {
                        let Some((d, next)) = next(text, at) else {
                            return false;
                        };
                        if d == *c {
                            (p, t, star) = (q + 1, next, Some((q, next)));
                            break;
                        }
                        at = next;
                    }
                }
                // a set, tried at each place in turn
                _ => {
                    let Some((_, next)) = next(text, from) else {
                        return false;
                    };
                    (p, t, star) = (q, from, Some((q, next)));
                }
            }
        }
    }

    /// Whether the glob matches these code points.
    pub fn matches_points(&self, points: impl Iterator<Item = u32>) -> bool {
        self.matches(&text(points))
    }
}

impl Step {
    /// Whether a step that is not a star takes this character.
    fn takes(&self, c: char) -> bool {
        match self {
            Step::One => true,
            Step::Char(d) => c == *d,
            Step::Set { outside, ranges } => {
                ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi) != *outside
            }
            Step::Open => false,
            Step::Star => unreachable!("a star is matched as a run"),
        }
    }
}

/// The set past a `[`: one of `outside` first puts it outside, a `]`
/// first (after that) is itself, and a `-` between a character and
/// another, not `]`, is a range; a range's end starts no other.
fn set(chars: &mut std::iter::Peekable<impl Iterator<Item = char>>, outside: &[char]) -> Step {
    let outside = chars.next_if(|c| outside.contains(c)).is_some();
    let mut ranges = vec![];
    if chars.next_if_eq(&']').is_some() {
        ranges.push((']', ']'));
    }
    let mut prior = None;
    while let Some(c) = chars.next() {
        match prior {
            _ if c == ']' => return Step::Set { outside, ranges },
            Some(lo) if c == '-' && chars.peek().is_some_and(|&n| n != ']') => {
                let hi = chars.next().expect("peeked");
                ranges.push((lo, hi));
                prior = None;
            }
            _ => {
                ranges.push((c, c));
                prior = Some(c);
            }
        }
    }
    Step::Open
}

/// A pattern `Glob::unix` reads, spelled as SQLite's GLOB reads it alike:
/// each set opened by `[!` opened by `[^`.
pub fn sqlite(pattern: &str) -> std::borrow::Cow<'_, str> {
    if !pattern.contains("[!") {
        return pattern.into();
    }
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        out.push(c);
        if c != '[' {
            continue;
        }
        // a set, read as `set` reads it: what puts it outside, a `]` then
        // a member, and members up to the `]` closing it
        if chars.next_if(|&c| c == '!' || c == '^').is_some() {
            out.push('^');
        }
        out.extend(chars.next_if_eq(&']'));
        for c in chars.by_ref() {
            out.push(c);
            if c == ']' {
                break;
            }
        }
    }
    out.into()
}

/// The character at byte `at` of the text, and the byte past it.
fn next(text: &str, at: usize) -> Option<(char, usize)> {
    let c = text[at..].chars().next()?;
    Some((c, at + c.len_utf8()))
}

/// Text up to its first NUL, as C reads it.
fn before_nul(text: &str) -> &str {
    &text[..text.find('\0').unwrap_or(text.len())]
}

/// Code points as text, U+FFFD for one UTF-8 cannot hold.
fn text(points: impl Iterator<Item = u32>) -> String {
    points
        .map(|c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::Glob;

    #[test]
    fn globs_match_as_sqlite_reads_them() {
        let glob = |p: &str, t: &str| Glob::parse(p).matches(t);
        assert!(glob("some*", "some_tag") && !glob("some*", "Some_tag"));
        assert!(glob("[^a-c]x", "dx") && glob("[]]", "]") && !glob("[abc", "a"));
        // a NUL ends the text, and a lone surrogate is U+FFFD
        assert!(glob("a", "a\0b"));
        let (lone, fffd) = (0xD800, u32::from(char::REPLACEMENT_CHARACTER));
        assert!(Glob::of(&[lone]).matches_points([fffd].into_iter()));
        assert!(
            Glob::parse("b?c").matches_points([u32::from('b'), lone, u32::from('c')].into_iter())
        );
    }

    #[test]
    fn sets_read_as_sqlite_reads_them() {
        let glob = |p: &str, t: &str| Glob::parse(p).matches(t);
        // a `-` at either end, or after a range, is itself
        assert!(glob("[a-]", "-") && glob("[-a]", "-") && glob("[a-c-e]", "-"));
        assert!(!glob("[a-c-e]", "d"));
        // a `]` first, after any `^`, is itself, and starts no range
        assert!(glob("[]-a]", "-") && !glob("[]-a]", "^") && !glob("[^]]", "]"));
        // a range backwards is empty, and its ends are themselves
        assert!(glob("[z-a]", "z") && !glob("[z-a]", "m"));
        // a set takes one character, and an open one matches nothing
        assert!(glob("*[b]", "ab") && !glob("*[", "a[") && !glob("[", ""));
    }

    #[test]
    fn a_bang_puts_a_set_outside_as_unix_reads_it() {
        let unix = |p: &str, t: &str| Glob::unix(p).matches(t);
        assert!(unix("AB0[!1]", "AB02") && !unix("AB0[!1]", "AB01"));
        assert!(unix("AB0[!1]", "AB0!"));
        // SQLite's reading: a set holding `!`
        assert!(Glob::parse("AB0[!1]").matches("AB01") && Glob::parse("[!1]").matches("!"));
        // after the `!`, a `]` is a member; a `!` later is itself
        assert!(!unix("[!]]", "]") && unix("[!]]", "a"));
        assert!(unix("[]!]", "!") && unix("[a!]", "!") && unix("[[!]", "!"));
        assert!(unix("[!a-c]", "d") && !unix("[!a-c]", "b") && !unix("[!", ""));
    }

    #[test]
    fn a_unix_pattern_is_spelled_for_sqlite_alike() {
        assert_eq!(super::sqlite("AB0[!1]"), "AB0[^1]");
        assert_eq!(super::sqlite("[!]!]x[!!]"), "[^]!]x[^!]");
        // a `!` not first in a set, or past one, is kept
        assert_eq!(super::sqlite("[]!]![[!]"), "[]!]![[!]");
        assert_eq!(super::sqlite("[^!]"), "[^!]");
        assert_eq!(super::sqlite("a!b"), "a!b");
    }

    #[test]
    fn stars_take_bounded_work() {
        let pattern = "*a".repeat(5_000) + "b";
        assert!(!Glob::parse(&pattern).matches(&"a".repeat(6_000)));
        assert!(Glob::parse(&pattern).matches(&("a".repeat(6_000) + "b")));
    }

    /// Seeded draws (splitmix64), so a failure repeats.
    #[cfg(feature = "index")]
    struct Draw(u64);

    #[cfg(feature = "index")]
    impl Draw {
        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) % n as u64) as usize
        }

        fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len())]
        }
    }

    /// SQLite's own matcher: 0 for a match.
    #[cfg(feature = "index")]
    fn strglob(pattern: &str, text: &str) -> bool {
        let c = |s: &str| {
            let end = s.find('\0').unwrap_or(s.len());
            std::ffi::CString::new(&s[..end]).expect("no NUL before the end")
        };
        let (pattern, text) = (c(pattern), c(text));
        // SAFETY: both are NUL-terminated and outlive the call, which only
        // reads them.
        unsafe { rusqlite::ffi::sqlite3_strglob(pattern.as_ptr(), text.as_ptr()) == 0 }
    }

    #[test]
    #[cfg(feature = "index")]
    fn globs_match_as_sqlite_matches() {
        const POINTS: &[u32] = &[
            '*' as u32,
            '?' as u32,
            '[' as u32,
            ']' as u32,
            '^' as u32,
            '!' as u32,
            '-' as u32,
            'a' as u32,
            'b' as u32,
            'c' as u32,
            'é' as u32,
            '日' as u32,
            '😀' as u32,
            0xFFFD,
            0xFFFE,
            0xFFFF,
            0xD800,
            0xDFFF,
            0,
        ];
        use super::text;
        let mut draw = Draw(0x2545_F491_4F6C_DD1D);
        let mut points = |most: usize| -> Vec<u32> {
            let len = draw.below(most + 1);
            (0..len).map(|_| draw.pick(POINTS)).collect()
        };
        for _ in 0..200_000 {
            let (pattern, label) = (points(8), points(8));
            let glob = Glob::of(&pattern);
            let (pattern, label) = (text(pattern.into_iter()), text(label.into_iter()));
            assert_eq!(
                glob.matches(&label),
                strglob(&pattern, &label),
                "{pattern:?} against {label:?}"
            );
            // the Unix reading, as SQLite reads its spelling
            assert_eq!(
                Glob::unix(&pattern).matches(&label),
                strglob(&super::sqlite(&pattern), &label),
                "{pattern:?} read as Unix reads it against {label:?}"
            );
        }
    }

    #[test]
    #[cfg(feature = "index")]
    fn built_globs_match_as_sqlite_matches() {
        const CHARS: &[char] = &[
            'a', 'b', 'c', 'd', 'x', '-', '^', ']', '[', '*', '?', 'é', '日', '😀', '\u{FFFD}',
        ];
        const LITERALS: &[char] = &['a', 'b', 'c', 'x', '-', '^', ']', 'é', '日', '😀'];
        const MEMBERS: &[char] = &['a', 'b', 'x', 'é', '日', '😀'];
        const RANGES: &[(char, char)] = &[
            ('a', 'c'),
            ('b', 'x'),
            ('à', 'ö'),
            ('日', '月'),
            ('😀', '😂'),
        ];
        let point = |c: char, by: i32| {
            (c as u32)
                .checked_add_signed(by)
                .and_then(char::from_u32)
                .expect("a char")
        };
        let mut draw = Draw(0x51A7_E5C0_DE00_0001);
        let (mut cases, mut matched) = (0, 0);
        for _ in 0..20_000 {
            // a pattern of up to 16 steps, a text it matches, and where in
            // that text each set's character is, with the set's ranges
            let (mut pattern, mut witness, mut sets) = (String::new(), vec![], vec![]);
            // the pattern as Unix reads it, a set outside by `!` or `^`
            let mut unix = String::new();
            for _ in 0..=draw.below(16) {
                match draw.below(10) {
                    0..=3 => {
                        let c = draw.pick(LITERALS);
                        pattern.push(c);
                        unix.push(c);
                        witness.push(c);
                    }
                    4 => {
                        pattern.push('?');
                        unix.push('?');
                        witness.push(draw.pick(CHARS));
                    }
                    5 | 6 => {
                        pattern.push('*');
                        unix.push('*');
                        for _ in 0..draw.below(3) {
                            witness.push(draw.pick(CHARS));
                        }
                    }
                    _ => {
                        let outside = draw.below(3) == 0;
                        let (mut members, mut ranges) = (vec![], vec![]);
                        let from = pattern.len();
                        pattern.push('[');
                        if outside {
                            pattern.push('^');
                        }
                        if draw.below(8) == 0 {
                            pattern.push(']');
                            members.push((']', ']'));
                        }
                        for _ in 0..=draw.below(3) {
                            if draw.below(2) == 0 {
                                let c = draw.pick(MEMBERS);
                                pattern.push(c);
                                members.push((c, c));
                            } else {
                                let (lo, hi) = draw.pick(RANGES);
                                pattern.extend([lo, '-', hi]);
                                members.push((lo, hi));
                                ranges.push((lo, hi));
                            }
                        }
                        if draw.below(8) == 0 {
                            pattern.push('-');
                            members.push(('-', '-'));
                        }
                        pattern.push(']');
                        let set = &pattern[from..];
                        match outside && draw.below(2) == 0 {
                            true => unix.push_str(&set.replacen("[^", "[!", 1)),
                            false => unix.push_str(set),
                        }
                        let held = |c: char| members.iter().any(|&(lo, hi)| lo <= c && c <= hi);
                        let c = if outside {
                            let others: Vec<char> =
                                CHARS.iter().copied().filter(|&c| !held(c)).collect();
                            draw.pick(&others)
                        } else {
                            let (lo, hi) = draw.pick(&members);
                            draw.pick(&[
                                lo,
                                hi,
                                char::from_u32((lo as u32 + hi as u32) / 2).unwrap(),
                            ])
                        };
                        sets.push((witness.len(), ranges));
                        witness.push(c);
                    }
                }
            }
            // the witness, then one character deleted, inserted or changed,
            // then a range's ends and the characters just past them
            let mut texts = vec![witness.clone()];
            if !witness.is_empty() {
                let mut text = witness.clone();
                text.remove(draw.below(text.len()));
                texts.push(text);
                let mut text = witness.clone();
                text[draw.below(witness.len())] = draw.pick(CHARS);
                texts.push(text);
            }
            let mut text = witness.clone();
            text.insert(draw.below(witness.len() + 1), draw.pick(CHARS));
            texts.push(text);
            let ranged: Vec<_> = sets.iter().filter(|(_, r)| !r.is_empty()).collect();
            if !ranged.is_empty() {
                let (at, ranges) = ranged[draw.below(ranged.len())];
                let (lo, hi) = draw.pick(ranges);
                for c in [lo, hi, point(lo, -1), point(hi, 1)] {
                    let mut text = witness.clone();
                    text[*at] = c;
                    texts.push(text);
                }
            }
            let glob = Glob::parse(&pattern);
            let unixed = Glob::unix(&unix);
            for (i, text) in texts.iter().enumerate() {
                let text: String = text.iter().collect();
                let sqlite = strglob(&pattern, &text);
                assert_eq!(glob.matches(&text), sqlite, "{pattern:?} against {text:?}");
                assert_eq!(unixed.matches(&text), sqlite, "{unix:?} against {text:?}");
                assert!(i > 0 || sqlite, "{text:?} was built to match {pattern:?}");
                (cases, matched) = (cases + 1, matched + usize::from(sqlite));
            }
        }
        // past the witnesses, a fair share of the mutations match too
        assert!(matched * 10 >= cases * 3, "{matched} of {cases} matched");
    }
}
