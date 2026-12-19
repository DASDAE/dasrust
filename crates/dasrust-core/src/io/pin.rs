//! The dascore release a `pyproject.toml` pins: its one requirement on
//! dascore in `[project].dependencies`, which must read `dascore==` and a
//! public version in PEP 440's canonical form, without an epoch or a local
//! part (spaces around `==` and letters in any case allowed). The build
//! script reads it, so any other form fails the build.

/// The release `[project].dependencies` pins dascore to, or why it pins none.
pub fn dependency_pin(project: &str) -> Result<&str, String> {
    let listed = dependencies(project).ok_or("no [project].dependencies array")?;
    let mut named = listed.into_iter().filter(|x| name(x) == "dascore");
    let found = named
        .next()
        .ok_or("no requirement on dascore in [project].dependencies")?;
    if named.next().is_some() {
        return Err("more than one requirement on dascore in [project].dependencies".into());
    }
    release(found).ok_or_else(|| {
        format!(
            "the requirement {found:?} is not dascore== a public version in canonical \
             form, without an epoch or a local part"
        )
    })
}

/// A requirement's name, as PEP 503 normalizes it.
fn name(requirement: &str) -> String {
    let given = requirement.trim_start();
    let end = given
        .find(|c: char| !(c.is_ascii_alphanumeric() || "-_.".contains(c)))
        .unwrap_or(given.len());
    given[..end].to_ascii_lowercase().replace(['_', '.'], "-")
}

/// The release of `dascore==<release>`.
fn release(requirement: &str) -> Option<&str> {
    let out = requirement
        .trim()
        .strip_prefix("dascore")?
        .trim_start()
        .strip_prefix("==")?
        .trim_start();
    is_version(out).then_some(out)
}

/// Whether `text` is a public version in PEP 440's canonical form, without
/// an epoch, its letters in any case: a release `N(.N)*`, then optionally a
/// pre-release (`aN`, `bN` or `rcN`), a `.postN` and a `.devN`.
fn is_version(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let mut rest = text.as_str();
    let mut spelled = number(&mut rest);
    while let Some(after) = rest.strip_prefix('.')
        && after.starts_with(|c: char| c.is_ascii_digit())
    {
        rest = after;
        number(&mut rest);
    }
    if let Some(tag) = ["a", "b", "rc"].iter().find(|t| rest.starts_with(**t)) {
        rest = &rest[tag.len()..];
        spelled &= number(&mut rest);
    }
    for tag in [".post", ".dev"] {
        if let Some(after) = rest.strip_prefix(tag) {
            rest = after;
            spelled &= number(&mut rest);
        }
    }
    spelled && rest.is_empty()
}

/// Whether `rest` starts with a number, taken from it.
fn number(rest: &mut &str) -> bool {
    let left = rest.trim_start_matches(|c: char| c.is_ascii_digit());
    let found = left.len() < rest.len();
    *rest = left;
    found
}

/// The strings of the `dependencies` array of the `[project]` table.
fn dependencies(project: &str) -> Option<Vec<&str>> {
    let mut table = "";
    let mut offset = 0;
    for line in project.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        let text = line.trim();
        if text.starts_with('[') {
            table = text.split('#').next().unwrap_or("").trim();
            continue;
        }
        let Some(rest) = text.strip_prefix("dependencies") else {
            continue;
        };
        if table != "[project]" || !rest.trim_start().starts_with('=') {
            continue;
        }
        let value = &project[start + line.find('=')? + 1..];
        return strings(value.trim_start().strip_prefix('[')?);
    }
    None
}

/// The string literals of an array's body, to its closing bracket.
fn strings(body: &str) -> Option<Vec<&str>> {
    let mut out = vec![];
    let mut chars = body.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            ']' => return Some(out),
            '#' => {
                chars.find(|(_, c)| *c == '\n')?;
            }
            '"' | '\'' => {
                let mut escaped = false;
                let (end, _) = chars.find(|(_, x)| {
                    let closes = *x == c && !escaped;
                    escaped = c == '"' && *x == '\\' && !escaped;
                    closes
                })?;
                out.push(&body[at + 1..end]);
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(listed: &str) -> String {
        format!("[project]\nname = \"x\"\ndependencies = [\n    {listed}\n]\n")
    }

    #[test]
    fn the_shipped_pin() {
        let shipped = include_str!("../../../../pyproject.toml");
        assert_eq!(dependency_pin(shipped), Ok(env!("DASRUST_DASCORE_PIN")));
    }

    #[test]
    fn a_release_however_laid_out() {
        for listed in [
            "\"dascore==1.0.0b1\"",
            "'dascore==1.0.0b1',",
            "\"dascore == 1.0.0b1\", # the release\n\"numpy\"",
            "# was 'dascore==0.9'\n\"dascore==1.0.0b1\"",
        ] {
            assert_eq!(dependency_pin(&project(listed)), Ok("1.0.0b1"), "{listed}");
        }
        let inline = "[project]\ndependencies = [\"dascore==2\"]\n";
        assert_eq!(dependency_pin(inline), Ok("2"));
        for version in [
            "10.20.3",
            "1.0.0RC2",
            "1.2.post3",
            "1.2.dev4",
            "1.2a1.post2.dev3",
        ] {
            let listed = format!("\"dascore=={version}\"");
            assert_eq!(dependency_pin(&project(&listed)), Ok(version));
        }
    }

    #[test]
    fn any_other_form_is_refused() {
        for listed in [
            "\"DASCore==1.0.0b1\"",
            "\"dascore===1.0.0b1\"",
            "\"dascore>=1.0.0b1\"",
            "\"dascore~=1.0.0b1\"",
            "\"dascore==1.0.0b1,<2\"",
            "\"dascore==1.0.*\"",
            "\"dascore==1banana\"",
            "\"dascore==1.2b3junk\"",
            "\"dascore==1.\"",
            "\"dascore==1..2\"",
            "\"dascore==.1\"",
            "\"dascore==1.0b\"",
            "\"dascore==1.0.post\"",
            "\"dascore==1.0.0b1+local\"",
            "\"dascore==1!1.0\"",
            "\"dascore==\"",
            "\"dascore[extras]==1.0.0b1\"",
            "\"dascore==1.0.0b1; python_version >= '3.13'\"",
            "\"dascore @ git+https://host/repo@15645889d\"",
            "\"dascore==1.0.0b1\", \"dascore\"",
            "\"numpy\"",
            "",
        ] {
            assert!(dependency_pin(&project(listed)).is_err(), "{listed}");
        }
    }

    #[test]
    fn only_the_project_tables_dependencies() {
        let other = "[project.optional-dependencies]\ntest = [\"dascore[extras]==1\"]\n\
                     [tool.x]\ndependencies = [\"dascore==1\"]\n";
        assert!(dependency_pin(other).is_err());
        let both = format!("{}{other}", project("\"dascore==2\""));
        assert_eq!(dependency_pin(&both), Ok("2"));
    }
}
