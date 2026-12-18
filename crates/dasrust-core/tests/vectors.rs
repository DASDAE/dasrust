//! The identity hashes against vectors captured from dascore at the pin
//! (`scripts/capture_vectors.py`).

use dasrust_core::coords::exact_grid::ExactGrid;
use dasrust_core::coords::float_grid::FloatGrid;
use dasrust_core::coords::run::Run;
use dasrust_core::values::column::owned_buffer;
use dasrust_core::values::ids::{Json, h, hash_array, hash_scalar};
use dasrust_core::values::{Column, DType, Num, NumTy, TimeTy, TimeUnit};
use serde_json::Value;

fn vectors() -> Value {
    let text = include_str!("vectors.json");
    serde_json::from_str(text).expect("vectors.json is JSON")
}

fn to_json(value: &Value) -> Json {
    match value {
        Value::Null => Json::Null,
        Value::Number(n) => Json::Int(n.as_i128().expect("payload numbers are ints")),
        Value::String(s) => Json::str(s.clone()),
        Value::Array(items) => Json::List(items.iter().map(to_json).collect()),
        other => panic!("payloads hold no {other}"),
    }
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn scalar(v: &Value) -> Num {
    let value = v["value"].as_str().unwrap();
    match v["kind"].as_str().unwrap() {
        "pyint" => Num::PyInt(value.parse().unwrap()),
        "pyfloat" => Num::PyFloat(value.parse().unwrap()),
        "time" => {
            let unit = TimeUnit::parse(v["unit"].as_str().unwrap()).unwrap();
            let ty = TimeTy {
                delta: v["delta"].as_bool().unwrap(),
                unit,
                mult: 1,
            };
            Num::Time(value.parse().unwrap(), ty)
        }
        _ => {
            let (dtype, _) = DType::parse(v["dtype"].as_str().unwrap()).unwrap();
            match dtype.num_ty().unwrap() {
                NumTy::Int(t) => Num::Int(value.parse().unwrap(), t),
                NumTy::Float(t) => Num::Float(value.parse().unwrap(), t),
                other => panic!("no {other:?} scalars"),
            }
        }
    }
}

#[test]
fn json_text() {
    for v in vectors()["json"].as_array().unwrap() {
        let text = v["text"].as_str().unwrap();
        assert_eq!(
            Json::str(text).compact(),
            v["dumped"].as_str().unwrap(),
            "{text:?}"
        );
    }
}

#[test]
fn array_hashes() {
    for v in vectors()["arrays"].as_array().unwrap() {
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let descr = v["descr"].as_str().unwrap();
        let got = hash_array(Json::str(descr), &shape, &hex(v["bytes"].as_str().unwrap()));
        assert_eq!(got, v["hash"].as_str().unwrap(), "{descr} {shape:?}");
    }
}

#[test]
fn scalar_tokens() {
    for v in vectors()["scalars"].as_array().unwrap() {
        assert_eq!(
            hash_scalar(scalar(v)).unwrap(),
            v["hash"].as_str().unwrap(),
            "{v}"
        );
    }
}

#[test]
fn payload_ids() {
    for v in vectors()["payloads"].as_array().unwrap() {
        let got = h(v["domain"].as_str().unwrap(), to_json(&v["payload"]));
        assert_eq!(got, v["id"].as_str().unwrap(), "{v}");
    }
}

fn int(v: &Value) -> i64 {
    v.as_i64().unwrap()
}

/// A dascore `Grid` from its dumped fields, normalized as dascore does.
fn grid(v: &Value) -> Run {
    let origin = scalar(&v["origin"]);
    let step = scalar(&v["step_num"]);
    let (count, k0) = (int(&v["count"]), int(&v["k0"]));
    if int(&v["step_den"]) > 0 {
        let origin = origin.int_value().unwrap();
        let num = step.int_value().unwrap();
        let den = int(&v["step_den"]) as i128;
        Run::Exact(
            ExactGrid::new(
                origin,
                num,
                den,
                count,
                k0 as i128,
                int(&v["phase"]) as i128,
            )
            .unwrap(),
        )
    } else {
        let parent = v["parent_count"].as_i64();
        Run::Float(FloatGrid::new(origin, step, count, k0, parent, int(&v["stride"])).unwrap())
    }
}

fn same_grid(got: &Run, want: &Run) -> bool {
    match (got, want) {
        (Run::Exact(a), Run::Exact(b)) => a == b,
        (Run::Float(a), Run::Float(b)) => {
            a.origin.same(b.origin)
                && a.step.same(b.step)
                && (a.count, a.k0, a.stride, a.parent) == (b.count, b.k0, b.stride, b.parent)
        }
        _ => false,
    }
}

fn column(v: &Value) -> Column {
    let (dtype, big) = DType::parse(v["descr"].as_str().unwrap()).unwrap();
    let bytes = owned_buffer(hex(v["bytes"].as_str().unwrap()));
    Column::from_bytes(&dtype, big, &bytes).unwrap()
}

#[test]
fn grid_tables() {
    for v in vectors()["grids"].as_array().unwrap() {
        let run = grid(&v["grid"]);
        let (dtype, _) = DType::parse(v["dtype"].as_str().unwrap()).unwrap();
        let indices: Vec<i64> = v["indices"].as_array().unwrap().iter().map(int).collect();
        let labels = run.grid_labels(&indices, &dtype).unwrap();
        let want = column(&v["labels"]);
        assert_eq!(labels.dtype(), want.dtype(), "{}", v["grid"]);
        assert!(
            labels.array_equal(&want, true),
            "{}: {labels:?} != {want:?}",
            v["grid"]
        );
        assert!(
            run.grid_step(&dtype).unwrap().same(scalar(&v["step"])),
            "step of {}",
            v["grid"]
        );
        let resized = run.grid_resized(4, &dtype).unwrap();
        assert!(
            same_grid(&resized, &grid(&v["resized"])),
            "resized {}: {resized:?}",
            v["grid"]
        );
        let mut sliced = run.clone();
        for step in v["slices"].as_array().unwrap() {
            let args: Vec<i64> = step["args"].as_array().unwrap().iter().map(int).collect();
            sliced = sliced.grid_sliced(args[0], args[1], args[2]).unwrap();
            assert!(
                same_grid(&sliced, &grid(&step["grid"])),
                "slice {args:?} of {}: {sliced:?}",
                v["grid"]
            );
        }
    }
}
