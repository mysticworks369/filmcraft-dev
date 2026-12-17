//! SAM 2.1 Hiera model catalogue and local model store.
//!
//! Models are downloaded on demand into `<data dir>/models/<id>/` and never bundled with
//! FilmCraft. Every artifact is pinned to an exact Hugging Face revision of Meta's official
//! `facebook/sam2.1-hiera-*` Apache-2.0 repositories and checked against its SHA-256 and byte
//! length before use.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::Digest;

/// One downloadable file of a SAM 2.1 model.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// Which SAM 2.1 Hiera checkpoint variant to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelVariant {
    Tiny,
    Small,
    #[default]
    BasePlus,
    Large,
}

impl ModelVariant {
    pub const ALL: [Self; 4] = [Self::Tiny, Self::Small, Self::BasePlus, Self::Large];

    pub fn id(self) -> &'static str {
        match self {
            Self::Tiny => "sam2.1-hiera-tiny",
            Self::Small => "sam2.1-hiera-small",
            Self::BasePlus => "sam2.1-hiera-base-plus",
            Self::Large => "sam2.1-hiera-large",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Tiny => "Tiny",
            Self::Small => "Small",
            Self::BasePlus => "Base+",
            Self::Large => "Large",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "sam2.1-hiera-tiny" => Some(Self::Tiny),
            "small" | "sam2.1-hiera-small" => Some(Self::Small),
            "base_plus" | "base-plus" | "base+" | "baseplus" | "sam2.1-hiera-base-plus" => Some(Self::BasePlus),
            "large" | "sam2.1-hiera-large" => Some(Self::Large),
            _ => None,
        }
    }

    pub fn info(self) -> &'static ModelInfo {
        CATALOGUE.iter().find(|m| m.variant == self).expect("every ModelVariant is in CATALOGUE")
    }
}

/// A downloadable SAM 2.1 model entry.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelInfo {
    pub id: &'static str,
    pub variant: ModelVariant,
    pub name: &'static str,
    pub params_millions: f32,
    pub description: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub author: &'static str,
    pub source: &'static str,
    pub files: &'static [ModelFile],
}

impl ModelInfo {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

const LICENSE: &str = "Apache-2.0";
const LICENSE_URL: &str = "https://github.com/facebookresearch/sam2/blob/main/LICENSE";
const AUTHOR: &str = "Meta AI";

macro_rules! hf_sam2 {
    ($repo:literal, $rev:literal, $name:literal, $sha:literal, $size:expr) => {
        ModelFile { name: $name, url: concat!("https://huggingface.co/facebook/", $repo, "/resolve/", $rev, "/", $name), sha256: $sha, size: $size }
    };
}

static CATALOGUE: &[ModelInfo] = &[
    ModelInfo {
        id: "sam2.1-hiera-tiny",
        variant: ModelVariant::Tiny,
        name: "SAM 2.1 Tiny",
        params_millions: 38.9,
        description: "39 M params (~149 MB). Fastest; great for clean, high-contrast subjects.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/facebook/sam2.1-hiera-tiny",
        files: &[
            hf_sam2!(
                "sam2.1-hiera-tiny",
                "de431c4043854a71d8101e17995dfe596bf101a5",
                "config.json",
                "860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
                5695
            ),
            hf_sam2!(
                "sam2.1-hiera-tiny",
                "de431c4043854a71d8101e17995dfe596bf101a5",
                "model.safetensors",
                "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
                155_908_064
            ),
        ],
    },
    ModelInfo {
        id: "sam2.1-hiera-small",
        variant: ModelVariant::Small,
        name: "SAM 2.1 Small",
        params_millions: 46.0,
        description: "46 M params (~176 MB). Stronger mid-stage backbone for moving subjects.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/facebook/sam2.1-hiera-small",
        files: &[
            hf_sam2!(
                "sam2.1-hiera-small",
                "ee5bba1d82bb8749febdf90f45e84b687142ba03",
                "config.json",
                "97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
                5698
            ),
            hf_sam2!(
                "sam2.1-hiera-small",
                "ee5bba1d82bb8749febdf90f45e84b687142ba03",
                "model.safetensors",
                "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
                184_305_280
            ),
        ],
    },
    ModelInfo {
        id: "sam2.1-hiera-base-plus",
        variant: ModelVariant::BasePlus,
        name: "SAM 2.1 Base+",
        params_millions: 80.8,
        description: "81 M params (~308 MB). Recommended default: strong occlusion & motion tracking.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/facebook/sam2.1-hiera-base-plus",
        files: &[
            hf_sam2!(
                "sam2.1-hiera-base-plus",
                "b7320756a13354e7530a63935656d35b2f91a290",
                "config.json",
                "8e24a93b6a40d4dad86eaec383ce7b4044f37ec6360136460f5ff2ce55f87390",
                5705
            ),
            hf_sam2!(
                "sam2.1-hiera-base-plus",
                "b7320756a13354e7530a63935656d35b2f91a290",
                "model.safetensors",
                "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780",
                323_476_296
            ),
        ],
    },
    ModelInfo {
        id: "sam2.1-hiera-large",
        variant: ModelVariant::Large,
        name: "SAM 2.1 Large",
        params_millions: 224.4,
        description: "224 M params (~856 MB). Maximum boundary accuracy and re-identification.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/facebook/sam2.1-hiera-large",
        files: &[
            hf_sam2!(
                "sam2.1-hiera-large",
                "665f8e2ad61cf5f53d65644ff27c8ee525124610",
                "config.json",
                "00446988cf4d617118d2d347eabe2c46aebed744628facdd540508be30b69ec3",
                5705
            ),
            hf_sam2!(
                "sam2.1-hiera-large",
                "665f8e2ad61cf5f53d65644ff27c8ee525124610",
                "model.safetensors",
                "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230",
                897_897_416
            ),
        ],
    },
];

pub const DEFAULT_MODEL: &str = "sam2.1-hiera-base-plus";

pub fn catalogue() -> &'static [ModelInfo] {
    CATALOGUE
}

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    if let Some(v) = ModelVariant::from_name(id) {
        return Some(v.info());
    }
    CATALOGUE.iter().find(|m| m.id == id)
}

pub fn model_dir(models_dir: &Path, m: &ModelInfo) -> PathBuf {
    models_dir.join(m.id)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['/', '\\'])
        && !matches!(name, "." | "..")
        && Path::new(name).components().count() == 1
        && Path::new(name).file_name().is_some_and(|part| part == name)
}

fn valid_file_quick(path: &Path, file: &ModelFile) -> bool {
    valid_name(file.name) && std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() == file.size)
}

fn valid_file_verified(path: &Path, file: &ModelFile) -> bool {
    if !valid_file_quick(path, file) {
        return false;
    }
    let Ok(mut input) = std::fs::File::open(path) else { return false };
    let mut hasher = sha2::Sha256::new();
    if std::io::copy(&mut input, &mut hasher).is_err() {
        return false;
    }
    format!("{:x}", hasher.finalize()).eq_ignore_ascii_case(file.sha256)
}

/// Fast UI check: every file exists with its exact pinned byte size.
/// Full SHA-256 verification runs during download and before loading weights.
pub fn installed_quick(models_dir: &Path, m: &ModelInfo) -> bool {
    let d = model_dir(models_dir, m);
    m.files.iter().all(|f| valid_file_quick(&d.join(f.name), f))
}

/// Full integrity check: every file exists and matches its pinned byte size and SHA-256.
pub fn installed(models_dir: &Path, m: &ModelInfo) -> bool {
    let d = model_dir(models_dir, m);
    m.files.iter().all(|f| valid_file_verified(&d.join(f.name), f))
}

/// Bytes still to download for `m`.
pub fn missing_bytes(models_dir: &Path, m: &ModelInfo) -> u64 {
    let d = model_dir(models_dir, m);
    m.files.iter().filter(|f| !valid_file_verified(&d.join(f.name), f)).map(|f| f.size).sum()
}

/// Download progress: `(bytes_done, bytes_total, filename)`; return `false` to cancel.
#[cfg(feature = "download")]
pub type DownloadProgress<'a> = &'a mut dyn FnMut(u64, u64, &str) -> bool;

/// Download missing files of `m` into `models_dir/<id>/` with SHA-256 verification.
#[cfg(feature = "download")]
pub fn download(models_dir: &Path, m: &ModelInfo, progress: DownloadProgress) -> Result<(), crate::SegmentError> {
    download_files(&model_dir(models_dir, m), m.files, progress)
}

#[cfg(feature = "download")]
pub fn download_files(dir: &Path, files: &[ModelFile], progress: DownloadProgress) -> Result<(), crate::SegmentError> {
    use crate::SegmentError;
    use std::io::{Read, Write};

    if let Some(file) = files.iter().find(|file| !valid_name(file.name)) {
        return Err(SegmentError::Download(format!("invalid model artifact name: {:?}", file.name)));
    }
    std::fs::create_dir_all(dir)?;
    let total: u64 = files.iter().filter(|f| !valid_file_verified(&dir.join(f.name), f)).map(|f| f.size).sum();
    let agent = agent();
    let mut done = 0u64;
    for f in files {
        let dest = dir.join(f.name);
        if valid_file_verified(&dest, f) {
            continue;
        }
        let part = dir.join(format!("{}.part", f.name));
        let resp = agent.get(f.url).call().map_err(|e| SegmentError::Download(format!("{}: {e}", f.url)))?;
        let mut body = resp.into_body();
        let mut reader = body.as_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = sha2::Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| SegmentError::Download(format!("{}: {e}", f.name)))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            got += n as u64;
            if !progress(done + got, total, f.name) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(SegmentError::Cancelled);
            }
        }
        out.flush()?;
        drop(out);
        let sha: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if sha != f.sha256 || got != f.size {
            let _ = std::fs::remove_file(&part);
            return Err(SegmentError::Download(format!("{}: checksum mismatch (got {sha}, {got} bytes; expected {}, {} bytes)", f.name, f.sha256, f.size)));
        }
        std::fs::rename(&part, &dest)?;
        done += f.size;
    }
    Ok(())
}

#[cfg(feature = "download")]
fn agent() -> ureq::Agent {
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .build()
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_has_all_four_variants_pinned_and_checksummed() {
        assert_eq!(catalogue().len(), 4);
        assert!(find(DEFAULT_MODEL).is_some());
        for variant in ModelVariant::ALL {
            let info = variant.info();
            assert_eq!(find(info.id).map(|m| m.variant), Some(variant));
            assert!(info.size() > 100_000_000, "{}", info.id);
            for f in info.files {
                assert!(f.url.starts_with("https://huggingface.co/facebook/sam2.1-hiera-"), "{}", f.url);
                assert!(f.url.contains("/resolve/") && f.url.ends_with(f.name));
                assert_eq!(f.sha256.len(), 64);
                assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }

    #[test]
    fn variant_parsing_accepts_short_and_full_ids() {
        assert_eq!(ModelVariant::from_name("tiny"), Some(ModelVariant::Tiny));
        assert_eq!(ModelVariant::from_name("small"), Some(ModelVariant::Small));
        assert_eq!(ModelVariant::from_name("base+"), Some(ModelVariant::BasePlus));
        assert_eq!(ModelVariant::from_name("base_plus"), Some(ModelVariant::BasePlus));
        assert_eq!(ModelVariant::from_name("sam2.1-hiera-large"), Some(ModelVariant::Large));
        assert_eq!(ModelVariant::from_name("unknown"), None);
    }

    #[test]
    fn integrity_check_rejects_corrupted_file() {
        static FILES: &[ModelFile] = &[ModelFile {
            name: "tiny.bin",
            url: "https://example.invalid/tiny.bin",
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            size: 3,
        }];
        let model = ModelInfo {
            id: "integrity-test",
            variant: ModelVariant::Tiny,
            name: "integrity test",
            params_millions: 1.0,
            description: "",
            license: "",
            license_url: "",
            author: "",
            source: "",
            files: FILES,
        };
        let root = tempfile::tempdir().unwrap();
        let directory = model_dir(root.path(), &model);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("tiny.bin"), b"bad").unwrap();
        assert!(installed_quick(root.path(), &model));
        assert!(!installed(root.path(), &model));
        std::fs::write(directory.join("tiny.bin"), b"abc").unwrap();
        assert!(installed(root.path(), &model));
    }
}
