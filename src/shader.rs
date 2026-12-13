//! Shader sources: compile-time IDs ([`ShaderID`], [`shader!`]) and the [`ShaderLibrary`]
//! they are read from (embedded, or from disk for hot reload).

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Folder the shader paths are relative to.
pub fn shaders_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders")
}

/// FNV-1a, 64 bits. `while` because `for` (iterators) isn't allowed in a const fn.
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

/// A WGSL source file, identified by its path relative to `shaders/` ('/' separators, e.g.
/// "2024/bisector.wgsl"). Built at compile time with [`shader!`], which also embeds the source:
/// the embedded text is the fallback when the file isn't loaded from disk (release builds,
/// tests, inline test shaders).
///
/// Equality and hashing use the path hash only.
#[derive(Clone, Copy, Debug)]
pub struct ShaderID {
    hash: u64,
    path: &'static str,
    embedded: &'static str,
}

impl ShaderID {
    pub const fn new(path: &'static str, embedded: &'static str) -> Self {
        Self { hash: Self::hash_path(path), path, embedded }
    }

    /// Hash of a path relative to `shaders/`, e.g. to find the ID of a changed file.
    pub const fn hash_path(path: &str) -> u64 {
        fnv1a_64(path.as_bytes())
    }

    pub const fn hash(&self) -> u64 {
        self.hash
    }

    pub const fn path(&self) -> &'static str {
        self.path
    }

    /// The source embedded at compile time.
    pub const fn embedded(&self) -> &'static str {
        self.embedded
    }

    pub fn disk_path(&self) -> PathBuf {
        shaders_root().join(self.path)
    }
}

impl PartialEq for ShaderID {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
    }
}

impl Eq for ShaderID {}

impl Hash for ShaderID {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// `shader!("path/to/shader.wgsl")`: a const [`ShaderID`] for a file of `shaders/`. Embeds the
/// file, so a wrong path is a compile error.
#[macro_export]
macro_rules! shader {
    ($path:literal) => {
        $crate::shader::ShaderID::new(
            $path,
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/", $path)),
        )
    };
}

/// A shader source loaded from disk.
pub struct Shader {
    id: ShaderID,
    content: String,
    timestamp: Option<SystemTime>,
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

impl Shader {
    /// Reads the file, or falls back to the embedded source if it can't (inline test shaders,
    /// missing file).
    pub fn new(id: ShaderID) -> Self {
        let path = id.disk_path();
        match std::fs::read_to_string(&path) {
            Ok(content) => Self { id, content, timestamp: modified(&path) },
            Err(_) => Self { id, content: id.embedded().to_owned(), timestamp: None },
        }
    }

    /// Re-reads the file if it changed on disk. Returns true if the content changed. A file
    /// that can't be read (an editor saving through delete + rename) keeps its old content.
    pub fn reload(&mut self) -> bool {
        let path = self.id.disk_path();
        let Some(last_modified) = modified(&path) else {
            return false;
        };
        if self.timestamp.is_some_and(|t| last_modified <= t) {
            return false;
        }
        let Ok(content) = std::fs::read_to_string(&path) else {
            return false;
        };
        self.timestamp = Some(last_modified);
        let changed = content != self.content;
        self.content = content;
        changed
    }

    pub fn id(&self) -> ShaderID {
        self.id
    }

    pub fn content(&self) -> &str {
        &self.content
    }
}

/// Where module sources come from: the text embedded at compile time, or the files of
/// `shaders/` (read the first time a module uses them, re-read by
/// [`ShaderLibrary::reload_changed`]). Interior mutability, so that pipeline builders only need
/// a shared reference.
pub struct ShaderLibrary {
    from_disk: bool,
    shaders: RefCell<HashMap<u64, Shader>>,
}

impl ShaderLibrary {
    /// Sources embedded in the binary (release builds, tests).
    pub fn embedded() -> Self {
        Self { from_disk: false, shaders: RefCell::default() }
    }

    /// Sources read from `shaders/`, for hot reload.
    pub fn from_disk() -> Self {
        Self { from_disk: true, shaders: RefCell::default() }
    }

    /// From disk in debug builds when the source tree is there, else embedded.
    pub fn for_build() -> Self {
        if cfg!(debug_assertions) && shaders_root().is_dir() { Self::from_disk() } else { Self::embedded() }
    }

    pub fn is_from_disk(&self) -> bool {
        self.from_disk
    }

    /// Source of `id`. From disk, the file is read the first time.
    pub fn source(&self, id: ShaderID) -> String {
        if !self.from_disk {
            return id.embedded().to_owned();
        }
        self.shaders.borrow_mut().entry(id.hash()).or_insert_with(|| Shader::new(id)).content().to_owned()
    }

    /// The loaded shader for a file path (absolute, or relative to `shaders/`), e.g. from a
    /// file watcher event.
    pub fn find(&self, path: &Path) -> Option<ShaderID> {
        let relative = path.strip_prefix(shaders_root()).unwrap_or(path);
        let key = relative.to_string_lossy().replace('\\', "/");
        self.shaders.borrow().get(&ShaderID::hash_path(&key)).map(Shader::id)
    }

    /// Re-reads the loaded shaders that changed on disk. Returns their paths.
    pub fn reload_changed(&self) -> Vec<&'static str> {
        let mut shaders = self.shaders.borrow_mut();
        shaders.values_mut().filter_map(|shader| shader.reload().then(|| shader.id().path())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_const_and_hash_the_path() {
        const ID: ShaderID = crate::shader!("cbt.wgsl");
        assert_eq!(ID.hash(), ShaderID::hash_path("cbt.wgsl"));
        assert_eq!(ID, ShaderID::new("cbt.wgsl", ""));
        assert_ne!(ID, crate::shader!("cbt_reduction.wgsl"));
        // FNV-1a reference values.
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn library_loads_from_disk_and_finds_paths() {
        const ID: ShaderID = crate::shader!("2024/bisector.wgsl");
        let library = ShaderLibrary::from_disk();
        assert_eq!(library.find(&ID.disk_path()), None);
        assert_eq!(library.source(ID), std::fs::read_to_string(ID.disk_path()).unwrap());
        assert_eq!(library.find(&ID.disk_path()), Some(ID));
        assert_eq!(library.find(Path::new("2024/bisector.wgsl")), Some(ID));
        assert_eq!(library.find(Path::new("2024/other.wgsl")), None);
        assert!(library.reload_changed().is_empty());
    }

    #[test]
    fn embedded_and_inline_sources() {
        const ID: ShaderID = ShaderID::new("test/inline.wgsl", "fn f() {}");
        assert_eq!(ShaderLibrary::embedded().source(ID), "fn f() {}");
        // Not on disk: falls back to the embedded text.
        assert_eq!(ShaderLibrary::from_disk().source(ID), "fn f() {}");
    }
}
