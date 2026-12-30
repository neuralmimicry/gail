use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use gail::{
    app, config::GailConfig, mirror_worker, model_rotation, orchestration::GailService,
    trainer_worker,
};
use tracing_subscriber::{EnvFilter, fmt};

#[derive(Debug, Parser)]
#[cfg_attr(not(feature = "elm"), allow(dead_code))]
#[command(name = "gail")]
#[command(about = "Gateway AI and neuromorphic middleware")]
#[command(version)]
struct Cli {
    #[arg(long, env = "GAIL_CONFIG", default_value = "gail.yaml")]
    config: PathBuf,
    #[arg(long, env = "GAIL_ROLE", value_enum, default_value_t = RuntimeRole::Serve)]
    role: RuntimeRole,
    /// Parse, interpolate and validate configuration without starting workers.
    #[arg(long)]
    check_config: bool,
    /// Fetch the model catalog once, print the rotation plan as JSON and exit.
    /// Publishes nothing and starts nothing, even when rotation is enabled.
    #[arg(long)]
    model_rotation_dry_run: bool,
    /// `elm-dataset-build`: last ledger/lake time included (unix seconds or
    /// YYYY-MM-DDTHH:MM:SSZ). Required for that role.
    #[arg(long)]
    as_of: Option<String>,
    /// `elm-dataset-build`: first advisory time included (default: all).
    #[arg(long)]
    dataset_since: Option<String>,
    /// `elm-dataset-build`: label horizon (default:
    /// `trading.markout_horizon_seconds`).
    #[arg(long)]
    dataset_horizon_seconds: Option<f64>,
    /// `elm-dataset-build`: read the ledger from a JSONL file instead of
    /// PostgreSQL (give the lake file too).
    #[arg(long)]
    dataset_ledger_jsonl: Option<PathBuf>,
    /// `elm-dataset-build`: read the market lake from a JSONL file.
    #[arg(long)]
    dataset_lake_jsonl: Option<PathBuf>,
    /// `elm-dataset-build`: trading state JSON with realised fills (default:
    /// `trading.data_path`).
    #[arg(long)]
    dataset_fills_json: Option<PathBuf>,
    /// `elm-dataset-build`: a datasheet to include with its sha256
    /// (repeatable).
    #[arg(long)]
    dataset_include_datasheet: Vec<PathBuf>,
    /// `elm-dataset-build`: minimum per-decision effect (bps) the evaluation
    /// splits are sized to detect (default: the served model's realised gap
    /// to always-hold).
    #[arg(long)]
    dataset_min_effect_bps: Option<f64>,
}

#[derive(Clone, Debug, ValueEnum)]
enum RuntimeRole {
    Serve,
    MirrorWorker,
    TrainerWorker,
    ElmTrainerWorker,
    /// Oneshot: build one ELM training dataset version under
    /// `elm.dataset_root` (read-only on Gail's stores) and exit.
    ElmDatasetBuild,
    /// Oneshot host executor for `model_rotation` (run from a systemd timer).
    ModelRotator,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let app_version = env!("CARGO_PKG_VERSION");
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    fmt().with_env_filter(filter).with_target(false).init();

    let cli = Cli::parse();
    tracing::info!(
        version = app_version,
        config = %cli.config.display(),
        role = ?cli.role,
        "Gail starting"
    );
    let config = GailConfig::load(&cli.config)?;
    // An invalid `trainer.teacher` section never fails loading; it only
    // turns the teacher off. Say so once, loudest on the trainer role.
    config
        .trainer
        .teacher
        .log_config_problem(matches!(cli.role, RuntimeRole::TrainerWorker));
    if cli.check_config {
        tracing::info!("Gail configuration validated; no runtime started");
        return Ok(());
    }
    if cli.model_rotation_dry_run {
        let rotation = &config.model_rotation;
        // Reuse the cached catalog's tensor classes, and plan from the
        // executor reports in `status_dir` when they are readable here.
        let previous = std::fs::read(&rotation.catalog_cache_path)
            .ok()
            .and_then(|raw| serde_json::from_slice(&raw).ok());
        // Vendor ranking: the cache when it is less than a day old, else a
        // fresh fetch (an operator-run dry run; nothing is published).
        let vendors = if rotation.vendor_discovery.enabled {
            let cached: Option<model_rotation::vendors::VendorReport> =
                std::fs::read(&rotation.vendor_discovery.cache_path)
                    .ok()
                    .and_then(|raw| serde_json::from_slice(&raw).ok());
            let now_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            match cached.filter(|report| {
                now_unix.saturating_sub(report.fetched_at_unix)
                    < rotation.vendor_discovery.refresh_seconds
            }) {
                Some(mut report) => {
                    report.renominate(rotation, now_unix);
                    Some(report)
                }
                None => {
                    let hub = model_rotation::catalog::HubClient::new(
                        &rotation.hf_api_base,
                        std::time::Duration::from_secs(rotation.request_timeout_seconds),
                    )?;
                    match model_rotation::vendors::fetch(rotation, &hub).await {
                        Ok(report) => Some(report),
                        Err(error) => {
                            tracing::warn!(%error, "vendor discovery failed; planning without it");
                            None
                        }
                    }
                }
            }
        } else {
            None
        };
        let effective = rotation.with_challengers(vendors.as_ref());
        let rotation = &effective;
        let catalog = model_rotation::catalog::fetch_catalog(rotation, previous.as_ref()).await?;
        let statuses: Vec<model_rotation::executor::HostStatus> =
            std::fs::read_dir(&rotation.status_dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|entry| std::fs::read(entry.path()).ok())
                .filter_map(|raw| serde_json::from_slice(&raw).ok())
                .collect();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut observations = model_rotation::planner::Observations::from_statuses(&statuses, now);
        observations.vendors = vendors;
        let plan = model_rotation::planner::plan(rotation, Some(&catalog), &observations);
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "catalog": catalog,
                "plan": plan,
            }))?
        );
        return Ok(());
    }
    match cli.role {
        RuntimeRole::Serve => {
            let service = GailService::new(config.clone()).await?;
            let router = app::build_router(service);
            let listener = tokio::net::TcpListener::bind(config.server.bind_addr.as_str()).await?;
            tracing::info!(
                version = app_version,
                bind_addr = %config.server.bind_addr,
                "Gail listening"
            );
            axum::serve(listener, router)
                .with_graceful_shutdown(app::shutdown_signal())
                .await?;
        }
        RuntimeRole::MirrorWorker => {
            if !config.mirror_worker.enabled {
                tracing::warn!(
                    "mirror worker role selected but mirror_worker.enabled=false; exiting"
                );
                return Ok(());
            }
            mirror_worker::run(config).await?;
        }
        RuntimeRole::TrainerWorker => {
            if !config.trainer.enabled {
                tracing::warn!("trainer worker role selected but trainer.enabled=false; exiting");
                return Ok(());
            }
            trainer_worker::run(config).await?;
        }
        RuntimeRole::ModelRotator => {
            let code = model_rotation::executor::run(config).await?;
            if code != 0 {
                std::process::exit(code);
            }
        }
        RuntimeRole::ElmTrainerWorker => {
            #[cfg(feature = "elm")]
            gail::elm::worker::run(config).await?;
            #[cfg(not(feature = "elm"))]
            return Err(
                "elm-trainer-worker requires a Gail binary built with --features elm".into(),
            );
        }
        RuntimeRole::ElmDatasetBuild => {
            #[cfg(feature = "elm")]
            {
                use gail::elm::dataset;
                let as_of = cli
                    .as_of
                    .as_deref()
                    .ok_or("elm-dataset-build requires --as-of")
                    .and_then(|value| dataset::parse_time(value).map_err(|_| "invalid --as-of"))?;
                let since = cli
                    .dataset_since
                    .as_deref()
                    .map(dataset::parse_time)
                    .transpose()?;
                let options = dataset::BuildOptions {
                    as_of,
                    since,
                    horizon_seconds: cli.dataset_horizon_seconds,
                    ledger_jsonl: cli.dataset_ledger_jsonl.clone(),
                    lake_jsonl: cli.dataset_lake_jsonl.clone(),
                    fills_json: cli.dataset_fills_json.clone(),
                    include_datasheets: cli.dataset_include_datasheet.clone(),
                    command: std::env::args().collect::<Vec<_>>().join(" "),
                    min_effect_bps: cli.dataset_min_effect_bps,
                };
                let directory = dataset::run(&config, options).await?;
                println!("{}", directory.display());
            }
            #[cfg(not(feature = "elm"))]
            return Err(
                "elm-dataset-build requires a Gail binary built with --features elm".into(),
            );
        }
    }
    Ok(())
}
