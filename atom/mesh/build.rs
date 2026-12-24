use std::process::Command;

const DEFAULT_VERSION: &str = "0.0.0";
const DEFAULT_PROJECT_NAME: &str = "atomesh";

const REPO_ROOT: &str = "../..";
/// ATOM's protos at their repository paths, by which atom_grpc.proto imports
/// engine_v1.proto. With this directory they are the binary's source, which
/// `git_source` names and `git_status` reads.
const PROTOS: [&str; 2] = [
    "atom/model_engine/zmq_protocol/engine_v1.proto",
    "atom/entrypoints/grpc/atom_grpc.proto",
];

/// Set a compile-time environment variable with the ATOM_MESH_ prefix
macro_rules! set_env {
    ($name:expr, $value:expr) => {
        println!("cargo:rustc-env=ATOM_MESH_{}={}", $name, $value);
    };
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // This crate's .protos are compiled by protox, but the smg-grpc-client
    // dependency's build script still runs protoc, so builds need it.
    {
        // atom_grpc.proto's engine_v1 fields take atom_engine::wire::pb's types.
        let [engine_proto, grpc_proto] = PROTOS;
        let engine_proto = protox::compile([engine_proto], [REPO_ROOT])?;
        tonic_prost_build::configure()
            .build_client(false)
            .build_server(false)
            .compile_fds(engine_proto)?;
        let grpc_proto = protox::compile([grpc_proto], [REPO_ROOT])?;
        tonic_prost_build::configure()
            .extern_path(".atom.engine.v1", "crate::atom_engine::wire::pb")
            .type_attribute(
                ".atom.grpc.v1.GetModelInfoResponse",
                "#[derive(serde::Serialize)]",
            )
            .compile_fds(grpc_proto)?;
        for proto in PROTOS {
            println!("cargo:rerun-if-changed={REPO_ROOT}/{proto}");
        }
    }
    #[cfg(feature = "ext-proc")]
    {
        let ext_proc_protos = protox::compile(
            [
                "envoy/service/ext_proc/v3/external_processor.proto",
                "grpc/health/v1/health.proto",
            ],
            ["proto"],
        )?;
        tonic_prost_build::configure()
            .include_file("ext_proc.rs")
            .compile_fds(ext_proc_protos)?;
        println!("cargo:rerun-if-changed=proto");
    }
    // Rebuild triggers: every top-level entry but `target` (each build writes
    // it), and the git files a commit or checkout rewrites. A new
    // file directly in this directory is not seen until one of those changes.
    for entry in std::fs::read_dir(".")?.flatten() {
        if entry.file_name() != "target" {
            println!("cargo:rerun-if-changed={}", entry.path().display());
        }
    }
    for name in ["HEAD", "logs/HEAD"] {
        let path = run_cmd("git", &["rev-parse", "--git-path", name]).unwrap_or_default();
        if std::path::Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }

    // Set version info environment variables
    // A wheel build names the version it is published as, which for a build
    // between releases is not Cargo.toml's (`0.2.0.dev202612070701`).
    println!("cargo:rerun-if-env-changed=ATOMESH_RELEASE_VERSION");
    let version = std::env::var("ATOMESH_RELEASE_VERSION")
        .ok()
        .filter(|version| !version.is_empty())
        .or_else(|| read_cargo_version().ok())
        .unwrap_or_else(|| DEFAULT_VERSION.to_string());
    let target = std::env::var("TARGET").unwrap_or_else(|_| get_rustc_host().unwrap_or_default());
    let profile = std::env::var("PROFILE").unwrap_or_default();

    set_env!("PROJECT_NAME", DEFAULT_PROJECT_NAME);
    set_env!("VERSION", version);
    set_env!(
        "BUILD_TIME",
        chrono::Utc::now().format("%Y-%m-%d %H:%M:%S UTC")
    );
    set_env!(
        "BUILD_MODE",
        if profile == "release" {
            "release"
        } else {
            "debug"
        }
    );
    set_env!("TARGET_TRIPLE", target);
    set_env!(
        "GIT_BRANCH",
        git_branch().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_COMMIT",
        git_commit().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_STATUS",
        git_status().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_SOURCE",
        git_source().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "RUSTC_VERSION",
        rustc_version().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "CARGO_VERSION",
        cargo_version().unwrap_or_else(|| "unknown".into())
    );

    Ok(())
}

fn read_cargo_version() -> Result<String, Box<dyn std::error::Error>> {
    let content = std::fs::read_to_string("Cargo.toml")?;
    let toml: toml::Value = toml::from_str(&content)?;
    toml.get("package")
        .and_then(|p| p.get("version"))
        .and_then(|v| v.as_str())
        .map(String::from)
        .ok_or_else(|| "Missing version in Cargo.toml".into())
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
}

fn git_branch() -> Option<String> {
    run_cmd("git", &["rev-parse", "--abbrev-ref", "HEAD"])
}

fn git_commit() -> Option<String> {
    run_cmd("git", &["rev-parse", "--short", "HEAD"])
}

/// The status of this directory and the protos only; `--no-optional-locks` keeps
/// git from taking the index lock a concurrent git command in the tree needs.
fn git_status() -> Option<String> {
    let protos = PROTOS.map(|proto| format!("{REPO_ROOT}/{proto}"));
    let mut args = vec!["--no-optional-locks", "status", "--porcelain", "--", "."];
    args.extend(protos.iter().map(String::as_str));
    run_cmd("git", &args).map(|s| if s.is_empty() { "clean" } else { "dirty" }.into())
}

/// The git ids, at HEAD, of this directory and of each proto. Equal ids are
/// equal source, whatever the commit; `snapshot.sh` stamps the same ids.
fn git_source() -> Option<String> {
    let protos = PROTOS.map(|proto| format!("HEAD:{proto}"));
    let mut args = vec!["rev-parse", "HEAD:./"];
    args.extend(protos.iter().map(String::as_str));
    run_cmd("git", &args).map(|ids| ids.replace('\n', " "))
}

fn rustc_version() -> Option<String> {
    run_cmd("rustc", &["--version"])
}

fn cargo_version() -> Option<String> {
    run_cmd("cargo", &["--version"])
}

fn get_rustc_host() -> Option<String> {
    run_cmd("rustc", &["-vV"])?
        .lines()
        .find(|l| l.starts_with("host: "))
        .and_then(|l| l.strip_prefix("host: "))
        .map(|s| s.trim().to_string())
}
