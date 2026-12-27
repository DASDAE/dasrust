//! Random sections of a recording merged in several ways: every sample
//! recorded comes out once, but for two limits (`dropped_first`, `known`), and
//! one merge moves no label past its bound. Samples are numbers, one of each place recorded, so
//! what was lost or doubled is known. And random spools of several groups,
//! each of which merges as it does alone.
#![cfg(feature = "spool")]

use std::collections::HashMap;

use dasrust::{
    Attrs, Conflict, Coord, Data, Error, Labels, Merge, Patch, Ratio, Result, Spool, Tolerance,
    Value, array, coordinate, exact_time, labels, manager, range, same_coords, times,
};

const T0: i64 = 1_700_000_000_000_000_000;

struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = (self.0)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 ^ (self.0 >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

/// What kind of labels the sections have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Even,
    Falling,
    Narrow,
    Integers,
    Dates,
    Uneven,
    UnevenDates,
}

const KINDS: [Kind; 7] = [
    Kind::Even,
    Kind::Falling,
    Kind::Narrow,
    Kind::Integers,
    Kind::Dates,
    Kind::Uneven,
    Kind::UnevenDates,
];

/// How the sections lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Lie {
    /// Each a step after the one before, all of one spacing.
    Exact,
    /// Off that by up to 0.19 steps.
    Off,
    /// Off, and their spacings up to 4 % off.
    Spaced,
    /// Spaced so, each anywhere past the end of the one before.
    Near,
    /// Exact, and some hold the last places of the one before too.
    Twice,
}

const LIES: [Lie; 5] = [Lie::Exact, Lie::Off, Lie::Spaced, Lie::Near, Lie::Twice];

/// A section: the number of its first place, and its labels, in steps.
struct Section {
    first: usize,
    at: Vec<f64>,
}

fn sections(kind: Kind, lie: Lie, random: &mut Random) -> Vec<Section> {
    let uneven = matches!(kind, Kind::Uneven | Kind::UnevenDates);
    let (mut out, mut first, mut at, mut before) = (vec![], 0, 0.0, 1.0);
    let gap = |random: &mut Random| random.between(0.5, 3.0);
    let mut places: Vec<f64> = vec![];
    for k in 0..2 + random.below(5) {
        let n = 4 + random.below(if k % 2 == 0 { 8 } else { 150 });
        if uneven {
            // cut from one set of places
            let twice = match lie {
                Lie::Twice if k > 0 => random.below(4).min(places.len()),
                _ => 0,
            };
            for _ in 0..n {
                at += gap(random);
                places.push(at);
            }
            let from = first - twice;
            out.push(Section {
                first: from,
                at: places[from..].to_vec(),
            });
            first += n;
            continue;
        }
        let step = match (lie, kind) {
            (Lie::Spaced | Lie::Near, Kind::Integers) => 1.0 + random.below(3) as f64 * 0.04,
            (Lie::Spaced | Lie::Near, _) => 1.0 + random.between(-0.04, 0.04),
            _ => 1.0,
        };
        let rounded = kind == Kind::Integers;
        let off = match lie {
            Lie::Off | Lie::Spaced if k > 0 && !rounded => random.between(-0.19, 0.19),
            // most often a little more than the 0.2 steps past the end within
            // which it is taken for the last
            Lie::Near if k > 0 && !rounded => before * (random.unit().powi(2) * 1.29 - 0.79),
            _ => 0.0,
        };
        let twice = match lie {
            Lie::Twice if k > 0 => random.below(4),
            _ => 0,
        };
        let start = at + off - twice as f64;
        out.push(Section {
            first: first - twice,
            at: (0..n + twice).map(|j| start + step * j as f64).collect(),
        });
        at = start + step * (n + twice) as f64;
        before = step;
        first += n;
    }
    out
}

fn dimension(kind: Kind) -> &'static str {
    match kind {
        Kind::Dates | Kind::UnevenDates => "time",
        _ => "distance",
    }
}

/// The step of the labels a section's are counted in.
fn scale(kind: Kind) -> f64 {
    match kind {
        Kind::Falling => -2.5,
        Kind::Integers => 25.0,
        Kind::Dates | Kind::UnevenDates => 1e7,
        _ => 1.0,
    }
}

fn labelled(kind: Kind, at: &[f64]) -> Coord {
    let shape = [at.len()];
    let scaled = at.iter().map(|x| x * scale(kind));
    match kind {
        Kind::Even | Kind::Falling | Kind::Uneven => {
            array(&scaled.collect::<Vec<f64>>(), &shape, Some("m"))
        }
        Kind::Narrow => array(&scaled.map(|x| x as f32).collect::<Vec<_>>(), &shape, None),
        Kind::Integers => {
            let whole: Vec<i64> = scaled.map(|x| x.round() as i64).collect();
            range(whole[0], whole[1] - whole[0], at.len(), None)
        }
        Kind::Dates => {
            let ticks: Vec<i64> = scaled.map(|x| T0 + x.round() as i64).collect();
            let step = Ratio::from_integer(i128::from(ticks[1] - ticks[0]));
            exact_time(ticks[0], step, at.len())
        }
        Kind::UnevenDates => {
            let ticks: Vec<i64> = scaled.map(|x| T0 + x.round() as i64).collect();
            times(&ticks, &shape)
        }
    }
    .unwrap()
}

fn patch(kind: Kind, section: &Section) -> Patch {
    let dim = dimension(kind);
    let coords = manager(&[dim], vec![(dim, None, labelled(kind, &section.at))]).unwrap();
    let numbers = section.first..section.first + section.at.len();
    let data = Data::from_vec(numbers.map(|k| k as f64).collect(), vec![section.at.len()]);
    Patch::new(data.unwrap(), coords, Attrs::new()).unwrap()
}

/// Each sample's number and its label, in steps.
fn held(kind: Kind, patch: &Patch) -> Vec<(usize, f64)> {
    let labels = coordinate(patch.coords(), dimension(kind)).unwrap();
    let labels: Vec<f64> = match labels.labels().unwrap().unwrap() {
        Labels::Float(at) => at,
        Labels::Int(at) => at.into_iter().map(|x| x as f64).collect(),
        Labels::Time(at) => at.into_iter().map(|x| (x - T0) as f64).collect(),
        other => panic!("{other:?}"),
    };
    let samples = patch.view::<f64>().unwrap();
    let numbers = samples.iter().map(|x| *x as usize);
    numbers
        .zip(labels.into_iter().map(|x| x / scale(kind)))
        .collect()
}

fn merged(kind: Kind, patches: &[Patch], how: &Merge) -> Vec<Patch> {
    let spool = Spool::new(patches.to_vec()).unwrap();
    let spool = spool.merge_with(dimension(kind), how).unwrap();
    spool.iter().map(|p| p.unwrap().load().unwrap()).collect()
}

/// Lost, doubled, moved past the bound: how many sets of sections had each
/// by each way of merging.
type Faults = HashMap<(Kind, Lie, &'static str, &'static str), usize>;

/// The first samples that dascore's rule drops where their section joins: past
/// what counts as recorded twice, but the next one is near enough to the end
/// before them for a seam. By `max_shift` alone they lie 0.2 to 0.28 steps past
/// the end, and their section's steps are smaller.
fn dropped_first(lie: Lie, sections: &[Section], how: &Merge) -> Vec<usize> {
    let widest = match how.tolerance {
        Some(Tolerance::Steps(steps)) => steps.max(1.2),
        _ => 1.2,
    };
    let step = |s: &Section| s.at[1] - s.at[0];
    let pairs = sections.windows(2).filter(|_| lie == Lie::Near);
    let dropped = pairs.filter(|pair| {
        let past = |at: f64| (at - pair[0].at[pair[0].at.len() - 1]) / step(&pair[0]);
        past(pair[1].at[0]) > 0.2 && past(pair[1].at[1]) < widest + 1e-3
    });
    dropped.map(|pair| pair[1].first).collect()
}

fn search(how: &Merge, dated: bool, bound: f64, sets: usize) -> (Faults, HashMap<Kind, usize>) {
    let mut faults: Faults = HashMap::new();
    let mut joins: HashMap<Kind, usize> = HashMap::new();
    for kind in KINDS {
        if dated && !matches!(kind, Kind::Dates | Kind::UnevenDates) {
            continue;
        }
        for lie in LIES {
            let mut random = Random(7);
            for _ in 0..sets {
                let sections = sections(kind, lie, &mut random);
                let patches: Vec<Patch> = sections.iter().map(|s| patch(kind, s)).collect();
                let mut own: HashMap<usize, Vec<f64>> = HashMap::new();
                for (number, label) in patches.iter().flat_map(|p| held(kind, p)) {
                    own.entry(number).or_default().push(label);
                }
                let dropped = dropped_first(lie, &sections, how);
                let once = merged(kind, &patches, how);
                *joins.entry(kind).or_default() += patches.len() - once.len();
                let turns = |order: &mut dyn Iterator<Item = &Patch>| {
                    let mut made: Vec<Patch> = vec![];
                    for patch in order {
                        made.push(patch.clone());
                        made = merged(kind, &made, how);
                    }
                    made
                };
                let ways = [
                    ("twice", merged(kind, &once, how)),
                    ("in turns", turns(&mut patches.iter())),
                    ("backward", turns(&mut patches.iter().rev())),
                    ("once", once),
                ];
                for (way, made) in ways {
                    // in which patch each number is
                    let mut found: HashMap<usize, usize> = HashMap::new();
                    let mut doubled = false;
                    let mut far = false;
                    for (k, patch) in made.iter().enumerate() {
                        let held = held(kind, patch);
                        // (the bound counts in steps of the merged patch)
                        let most = bound * (held[1].1 - held[0].1).abs();
                        for (number, label) in held {
                            doubled |= found.insert(number, k).is_some();
                            let moved = own[&number].iter().map(|x| (x - label).abs());
                            far |= moved.fold(f64::INFINITY, f64::min) > most;
                        }
                    }
                    let mut fault = |what, is: bool| {
                        if is {
                            *faults.entry((kind, lie, way, what)).or_default() += 1;
                        }
                    };
                    let joined = |n: &usize| found.get(&(n - 1)) == found.get(&(n + 1));
                    let known = |n: &usize| dropped.contains(n) && joined(n);
                    let mut lost = own.keys().filter(|n| !found.contains_key(n));
                    fault("lost", lost.any(|n| !known(n)));
                    fault("doubled", doubled);
                    fault("moved", far && way == "once");
                }
            }
        }
    }
    (faults, joins)
}

/// Known limit: merging again what was merged may lose a sample where the
/// spacings differ by per cents. A label moved by a fifth of a step comes
/// within a fifth of a section that starts less than two fifths past it;
/// dates, moved by more, also of one that starts where it should. One merge
/// loses none but those of `dropped_first`.
fn known((kind, lie, way, what): (Kind, Lie, &str, &str)) -> bool {
    let near = lie == Lie::Near || (lie == Lie::Spaced && kind == Kind::Dates);
    near && way != "once" && what == "lost"
}

fn sets() -> usize {
    let given = std::env::var("MERGE_SETS").ok();
    given.map_or(20, |n| n.parse().unwrap())
}

#[test]
fn every_sample_comes_out_once() {
    // (four of a float32 label's last digits are some 0.001 steps)
    for tolerance in [None, Some(0.0), Some(1.5)] {
        let mut how = Merge::default();
        if let Some(steps) = tolerance {
            how = how.tolerance(Tolerance::Steps(steps));
        }
        let (faults, joins) = search(&how, false, 0.201, sets());
        let dated = |kind: Kind| matches!(kind, Kind::Dates | Kind::UnevenDates);
        let faults: Vec<_> = (faults.iter())
            // dates are moved by any number of steps, as in dascore
            .filter(|((kind, _, _, what), _)| !(dated(*kind) && *what == "moved"))
            .filter(|(fault, _)| !known(**fault))
            .collect();
        assert!(faults.is_empty(), "{tolerance:?}: {faults:#?}");
        assert!(joins.len() == KINDS.len(), "{joins:?}");
    }
}

/// Dates under a bound on how far a clock's drift moves them. Within 0.2 steps
/// a second merge too loses none of sections that start a step after the end
/// of the one before.
#[test]
fn every_date_comes_out_once_within_a_max_drift() {
    for most in [0.05, 0.2, 1.0, 3.0] {
        let how = Merge::default().max_drift(most);
        let (mut faults, _) = search(&how, true, most + 0.001, sets());
        faults.retain(|fault, _| !known(*fault) || (most <= 0.2 && fault.1 != Lie::Near));
        assert!(faults.is_empty(), "{most}: {faults:#?}");
    }
}

/// Pieces of one group, tagged `tag`, along `dim`: of a spacing, units, another
/// dimension and coordinates beside it that are the group's own, some
/// pieces without one of these coordinates. They touch, overlap or lie apart.
fn pieces(dim: &str, tag: &str, random: &mut Random) -> Vec<Patch> {
    let spacing = [98, 100, 102, 104, 200][random.below(5)];
    let units = ["m", "km", "ft"][random.below(3)];
    let across = [None, Some("channel"), Some("depth")][random.below(3)];
    let (aux, depth) = (random.below(3), across.is_none() && random.below(2) == 0);
    let mut at = random.below(40) as i64;
    let mut out = vec![];
    for k in 0..1 + random.below(4) {
        let n = 5 + random.below(20);
        let along = match dim {
            "time" => exact_time(T0 + at * spacing, Ratio::from(i128::from(spacing)), n),
            _ => range(at * spacing, spacing, n, Some(units)),
        };
        let mut coords = vec![(dim, None, along.unwrap())];
        if let Some(name) = across {
            coords.insert(0, (name, None, range(0i64, 1, 2, None).unwrap()));
        }
        let numbers: Vec<f64> = (0..n).map(|j| (at + j as i64) as f64).collect();
        if depth {
            coords.push(("depth", Some(dim), array(&numbers, &[n], None).unwrap()));
        }
        if aux > 0 && random.below(4) > 0 {
            let texts: Vec<String> = numbers.iter().map(f64::to_string).collect();
            let rider = match aux {
                1 => array(&numbers, &[n], None),
                _ => labels(&texts),
            };
            coords.push(("aux", Some(dim), rider.unwrap()));
        }
        let dims: Vec<&str> = across.into_iter().chain([dim]).collect();
        let shape = [vec![2; dims.len() - 1], vec![n]].concat();
        let data = Data::from_vec(numbers.repeat(dims.len()), shape).unwrap();
        let id = format!("{tag}{k}");
        let attrs: Attrs = [("tag", Value::from(tag)), ("data_id", id.as_str().into())]
            .into_iter()
            .collect();
        out.push(Patch::new(data, manager(&dims, coords).unwrap(), attrs).unwrap());
        at += n as i64 + [0, 0, 0, -3, 4][random.below(5)];
    }
    out
}

/// What no patch of another group changes: each group's patches are those of
/// its merge alone, and those of all come in the order of their first labels.
#[test]
fn each_group_merges_as_it_does_alone() {
    let mut random = Random(11);
    let (mut joined, mut refused) = (0, 0);
    for k in 0..20 * sets() {
        let dim = ["time", "distance"][k % 2];
        let tags = &["a", "b", "c", "d"][..2 + random.below(3)];
        let mut patches: Vec<(f64, &str, Patch)> = vec![];
        for tag in tags {
            let own = pieces(dim, tag, &mut random);
            patches.extend(own.into_iter().map(|patch| (random.unit(), *tag, patch)));
        }
        patches.sort_by(|a, b| a.0.total_cmp(&b.0));
        let policies = [Conflict::Raise, Conflict::Drop, Conflict::KeepFirst];
        let mut how = Merge::default().conflict(policies[random.below(3)]);
        let windows = random.below(3) == 0;
        if windows {
            let steps = 100.0 * random.between(4.0, 25.0);
            how = how.keep_partial(random.below(2) == 0);
            how = how.length(if dim == "time" { steps * 1e-9 } else { steps });
        }
        let merged = |kept: &dyn Fn(&str) -> bool| -> Result<Vec<Patch>> {
            let own = patches.iter().filter(|(_, tag, _)| kept(tag));
            let spool = Spool::new(own.map(|(_, _, patch)| patch.clone()))?;
            spool.merge_with(dim, &how)?.iter().collect()
        };
        let mut alone = vec![];
        let mut why = vec![];
        for tag in tags {
            match merged(&|other| other == *tag) {
                Ok(own) => alone.push((*tag, own)),
                Err(error) => why.push(error),
            }
        }
        // a group too short for a window leaves the others theirs
        let short = |e: &Error| e.kind() == Some(dasrust::Kind::NoOutput);
        let all = merged(&|_| true);
        if alone.is_empty() || !why.iter().all(short) {
            let error = all.unwrap_err().to_string();
            assert!(
                why.iter().any(|e| e.to_string() == error),
                "{error}: {why:?}"
            );
            refused += 1;
            continue;
        }
        let all = all.unwrap();
        let count: usize = alone.iter().map(|(_, own)| own.len()).sum();
        assert_eq!(all.len(), count);
        for (tag, own) in alone {
            let held = |patch: &&Patch| patch.attrs().get("tag") == Some(&tag.into());
            let gots: Vec<&Patch> = all.iter().filter(held).collect();
            assert_eq!(gots.len(), own.len(), "{tag}");
            for (got, own) in gots.into_iter().zip(own) {
                assert_eq!(got.attrs(), &own.attrs().clone());
                assert!(same_coords(got.coords(), own.coords()).unwrap());
                assert_eq!(got.view::<f64>().unwrap(), own.view::<f64>().unwrap());
            }
        }
        let first = |patch: &Patch| {
            patch
                .coordinate(dim)
                .unwrap()
                .coord()
                .min()
                .unwrap()
                .unwrap()
                .as_f64()
        };
        assert!(windows || all.iter().map(first).is_sorted());
        joined += patches.len().saturating_sub(count);
    }
    assert!(joined > 100 && refused > 10, "{joined} {refused}");
}
