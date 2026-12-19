//! dascore's rule for an acquisition key (`validate_acquisition_key`): a
//! hive path's `acquisition_key` is indexed only where it holds.

use dasrust_core::values::text::py_repr;

/// The codes of a key, in order; only the location may be blank.
const PARTS: [&str; 4] = ["network", "fiber_array", "location", "acquisition"];

/// `PatchAttrs`' bound on a key's length, in characters.
const MAX_CHARS: usize = 64;

/// Why a key is refused, in dascore's words; None where it holds. An empty
/// key is unset, which holds.
pub fn problem(value: &str) -> Option<String> {
    if value.is_empty() {
        return None;
    }
    let codes: Vec<&str> = value.split('.').collect();
    if codes.len() != PARTS.len() {
        return Some(format!(
            "Invalid acquisition_key {}; got {} dot separated codes but expected {} ({}).",
            py_repr(value),
            codes.len(),
            PARTS.len(),
            PARTS.join(".")
        ));
    }
    for (code, part) in codes.iter().zip(PARTS) {
        let blank = part == "location";
        let legal = |c: char| c.is_ascii_alphanumeric() || c == '-';
        if (code.is_empty() && !blank) || !code.chars().all(legal) {
            let or_blank = if blank { " (or blank)" } else { "" };
            return Some(format!(
                "Invalid code {}; codes use letters, digits, and '-'{or_blank}.",
                py_repr(code)
            ));
        }
    }
    let chars = value.chars().count();
    (chars > MAX_CHARS).then(|| {
        format!(
            "Invalid acquisition_key {}; it is {chars} characters and the limit is {MAX_CHARS}.",
            py_repr(value)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_judged_as_dascore_judges_them() {
        for good in [
            "",
            "NET.array-1..A",
            "N.F.L.A",
            &format!("N.F.L.{}", "a".repeat(58)),
        ] {
            assert_eq!(problem(good), None, "{good}");
        }
        let refused = [
            (
                "N.F",
                "Invalid acquisition_key 'N.F'; got 2 dot separated codes but expected 4 \
                 (network.fiber_array.location.acquisition).",
            ),
            (
                "N..L.A",
                "Invalid code ''; codes use letters, digits, and '-'.",
            ),
            (
                "N.F.l_1.A",
                "Invalid code 'l_1'; codes use letters, digits, and '-' (or blank).",
            ),
            (
                "N.F.L.é",
                "Invalid code 'é'; codes use letters, digits, and '-'.",
            ),
        ];
        for (key, why) in refused {
            assert_eq!(problem(key).as_deref(), Some(why), "{key}");
        }
        let long = format!("N.F.L.{}", "a".repeat(59));
        let why =
            format!("Invalid acquisition_key '{long}'; it is 65 characters and the limit is 64.");
        assert_eq!(problem(&long), Some(why));
    }
}
