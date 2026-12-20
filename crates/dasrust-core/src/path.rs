//! A local path as dascore spells it: where an id is derived from it
//! (`_canonical_path`, `str(Path.resolve())`), where it states one
//! (`as_posix()`), and where a reader names the file it opens
//! (`str(Path(text))`).
//!
//! On Windows the filesystem resolves a path to its verbatim form
//! (`\\?\C:\data`, `\\?\UNC\server\share\data`), and Python's resolve
//! (`ntpath.realpath`) takes the prefix off (`C:\data`,
//! `\\server\share\data`) wherever the path without it resolves to the
//! same file; this asks the filesystem the same question.

use std::io;
use std::path::{Component, Path, PathBuf};

/// `path` as `as_posix()` spells it: on Windows, its separators `/`.
pub fn posix(path: &Path) -> String {
    let text = path.to_string_lossy();
    match cfg!(windows) {
        true => text.replace('\\', "/"),
        false => text.into_owned(),
    }
}

/// A local path's text as `Path(text)` takes it: on Windows, its
/// separators `\`. A URL is left as it is.
pub fn native(text: &str) -> PathBuf {
    match cfg!(windows) && !text.contains("://") {
        true => text.replace('/', r"\").into(),
        false => text.into(),
    }
}

/// What of `path` lies under `base`, as `relative_to` gives it: on
/// Windows, their cases aside.
pub fn under(path: &Path, base: &Path) -> Option<PathBuf> {
    let alike = |a: Component<'_>, b: Component<'_>| match cfg!(windows) {
        true => {
            let lower = |c: Component<'_>| c.as_os_str().to_string_lossy().to_lowercase();
            lower(a) == lower(b)
        }
        false => a == b,
    };
    let mut rest = path.components();
    for part in base.components() {
        rest.next().filter(|found| alike(*found, part))?;
    }
    Some(rest.as_path().to_path_buf())
}

/// `path` absolute, every link resolved, as Python's `Path.resolve()`
/// gives it: on Windows, without the verbatim prefix the resolution gives
/// where the path without it resolves to the same, unless `path` was
/// verbatim already. One over 260 characters loses it here even where
/// Windows' long paths are off, and Python, which asks without it, keeps it.
pub fn canonical(path: &Path) -> io::Result<PathBuf> {
    let resolved = std::fs::canonicalize(path)?;
    #[cfg(windows)]
    if !path
        .as_os_str()
        .as_encoded_bytes()
        .starts_with(VERBATIM.as_bytes())
        && let Some(plain) = resolved.to_str().and_then(unprefixed)
        && std::fs::canonicalize(&plain)
            .is_ok_and(|again| again.as_os_str() == resolved.as_os_str())
    {
        return Ok(PathBuf::from(plain));
    }
    Ok(resolved)
}

#[cfg(any(windows, test))]
const VERBATIM: &str = r"\\?\";

/// A verbatim path without its prefix, as `ntpath.realpath` takes it off:
/// a share's `\\?\UNC\` becomes `\\`; None for a path not verbatim.
#[cfg(any(windows, test))]
fn unprefixed(verbatim: &str) -> Option<String> {
    match verbatim.strip_prefix(r"\\?\UNC\") {
        Some(share) => Some(format!(r"\\{share}")),
        None => verbatim.strip_prefix(VERBATIM).map(String::from),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verbatim_path_loses_its_prefix_as_python_takes_it_off() {
        let cases = [
            (r"\\?\C:\data\a.h5", Some(r"C:\data\a.h5")),
            (r"\\?\c:\", Some(r"c:\")),
            (r"\\?\UNC\server\share\a.h5", Some(r"\\server\share\a.h5")),
            (r"\\?\UNC\server\share", Some(r"\\server\share")),
            // taken off here, and kept where the path without it resolves
            // elsewhere: a reserved name, a volume with no letter
            (r"\\?\C:\data\CON", Some(r"C:\data\CON")),
            (r"\\?\Volume{1}\a.h5", Some(r"Volume{1}\a.h5")),
            (r"C:\data\a.h5", None),
            (r"\\server\share\a.h5", None),
            (r"\\.\C:\data", None),
            ("/data/a.h5", None),
        ];
        for (given, plain) in cases {
            assert_eq!(unprefixed(given).as_deref(), plain, "{given}");
        }
    }

    #[test]
    fn a_path_resolves_to_the_file_it_names() {
        let dir = crate::tempdir::Dir::new("path");
        let file = dir.path().join("a.h5");
        std::fs::write(&file, b"").unwrap();
        let spelled = dir.path().join("sub").join("..").join("a.h5");
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let resolved = canonical(&spelled).unwrap();
        assert!(resolved.is_absolute());
        assert_eq!(canonical(&resolved).unwrap(), resolved);
        assert_eq!(
            std::fs::canonicalize(&resolved).unwrap(),
            std::fs::canonicalize(&file).unwrap()
        );
        assert!(canonical(&dir.path().join("absent")).is_err());
    }

    #[test]
    fn a_path_is_spelled_with_the_platform_s_separators() {
        let (stated, opened) = match cfg!(windows) {
            true => ("C:/data/a b/x.h5", r"C:\data\a b\x.h5"),
            false => ("/data/a b/x.h5", "/data/a b/x.h5"),
        };
        assert_eq!(native(stated).to_str(), Some(opened));
        assert_eq!(posix(Path::new(opened)), stated);
        assert_eq!(posix(&native(stated)), stated);
        let url = "s3://bucket/x.h5";
        assert_eq!(native(url).to_str(), Some(url));
    }

    #[test]
    fn a_path_lies_under_its_folder_in_any_case_on_windows() {
        let (base, inside) = match cfg!(windows) {
            true => (r"C:\Data\run", r"c:\data\RUN\sub\A.h5"),
            false => ("/Data/run", "/data/RUN/sub/A.h5"),
        };
        let found = under(Path::new(inside), Path::new(base));
        assert_eq!(found, cfg!(windows).then(|| Path::new("sub").join("A.h5")));
        let base = Path::new(base);
        assert_eq!(under(&base.join("a"), base), Some("a".into()));
        assert_eq!(under(base, base), Some("".into()));
        assert_eq!(under(&base.with_file_name("run2"), base), None);
        assert_eq!(under(base.parent().unwrap(), base), None);
    }

    #[cfg(unix)]
    #[test]
    fn on_unix_it_is_the_filesystem_s_resolution() {
        let dir = crate::tempdir::Dir::new("path");
        let file = dir.path().join("a.h5");
        std::fs::write(&file, b"").unwrap();
        let link = dir.path().join("link.h5");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        for path in [&file, &link] {
            assert_eq!(
                canonical(path).unwrap(),
                std::fs::canonicalize(path).unwrap()
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_drive_s_path_has_no_prefix() {
        let dir = crate::tempdir::Dir::new("path");
        let file = dir.path().join("a.h5");
        std::fs::write(&file, b"").unwrap();
        let resolved = canonical(&file).unwrap();
        let text = resolved.to_str().unwrap();
        assert!(!text.starts_with(VERBATIM), "{text}");
        assert_eq!(&text[1..3], r":\", "{text}");
        let verbatim = std::fs::canonicalize(&file).unwrap();
        assert_eq!(verbatim.to_str().unwrap(), format!(r"{VERBATIM}{text}"));
        // a verbatim path given stays verbatim, as Python keeps it
        assert_eq!(canonical(&verbatim).unwrap(), verbatim);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_share_s_path_has_no_prefix() {
        let dir = crate::tempdir::Dir::new("path");
        let file = dir.path().join("a.h5");
        std::fs::write(&file, b"").unwrap();
        let local = canonical(&file).unwrap();
        let local = local.to_str().unwrap();
        let (drive, rest) = local.split_at(1);
        // the drive's administrative share, which a machine may not serve
        // and CI's runners do
        let shared = format!(r"\\localhost\{drive}$\{}", &rest[2..]);
        if !Path::new(&shared).exists() && std::env::var_os("GITHUB_ACTIONS").is_none() {
            return;
        }
        let resolved = canonical(Path::new(&shared)).unwrap();
        let text = resolved.to_str().unwrap();
        assert_eq!(text.to_ascii_lowercase(), shared.to_ascii_lowercase());
    }
}
