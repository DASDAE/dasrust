//! The identity hashes against vectors captured from dascore at the pin
//! (`scripts/capture_vectors.py`).

use daso3_core::ids::{Json, h, hash_array, hash_scalar};
use daso3_core::values::{DType, Num, NumTy, TimeTy, TimeUnit};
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
