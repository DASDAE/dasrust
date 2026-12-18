//! The dascore release a `pyproject.toml` pins: its one requirement on
//! dascore in `[project].dependencies`, which must read `dascore==<release>`
//! (spaces around `==` allowed). The build script reads it, so any other
//! form fails the build.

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
    release(found).ok_or_else(|| format!("the requirement {found:?} is not dascore==<release>"))
}

/// A requirement's name, as PEP 503 normalizes it.
fn name(requirement: &str) -> String {
    let given = requirement.trim_start();
    let end = given
        .find(|c: char| !(c.is_ascii_alphanumeric() || "-_.".contains(c)))
        .unwrap_or(given.len());
    given[..end].to_ascii_lowercase().replace(['_', '.'], "-")
}

/// The release of `dascore==<release>`: digits first, then letters,
/// digits and single dots.
fn release(requirement: &str) -> Option<&str> {
    let out = requirement
        .trim()
        .strip_prefix("dascore")?
        .trim_start()
        .strip_prefix("==")?
        .trim_start();
    let spelled = out.starts_with(|c: char| c.is_ascii_digit())
        && out.chars().all(|c| c.is_ascii_alphanumeric() || c == '.')
        && !out.contains("..")
        && !out.ends_with('.');
    spelled.then_some(out)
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
