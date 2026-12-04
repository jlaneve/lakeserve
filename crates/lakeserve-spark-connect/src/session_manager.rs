use std::sync::Arc;
use std::time::Duration;

use datafusion::common::{Result, internal_datafusion_err};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::SessionConfig;
use lakeserve_common::actor::ActorSystem;
use lakeserve_common::config::AppConfig;
use lakeserve_common::runtime::RuntimeHandle;
use lakeserve_common_datafusion::catalog::display::DefaultCatalogDisplay;
use lakeserve_common_datafusion::session::config::SessionConfigService;
use lakeserve_common_datafusion::session::plan::PlanService;
use lakeserve_common_datafusion::session::user_defined_type::ClientUserDefinedTypes;
use lakeserve_common_datafusion::utils::datetime::config_time_zone;
use lakeserve_plan::catalog::SparkCatalogObjectDisplay;
use lakeserve_plan::formatter::SparkPlanFormatter;
use lakeserve_session::runtime::ServerResources;
use lakeserve_session::session_factory::{
    ServerSessionFactory, ServerSessionInfo, ServerSessionMutator, SessionJobRunnerFactory,
};
use lakeserve_session::session_manager::{SessionManager, create_session_manager};

use crate::error::SparkResult;
use crate::session::{SparkSession, SparkSessionOptions};

/// The session mutator that makes a server session a Spark session.
struct SparkSessionMutator {
    config: Arc<AppConfig>,
}

impl SparkSessionMutator {
    fn new(config: Arc<AppConfig>) -> Self {
        Self { config }
    }
}

impl ServerSessionMutator for SparkSessionMutator {
    fn mutate_config(
        &self,
        config: SessionConfig,
        info: &ServerSessionInfo,
    ) -> Result<SessionConfig> {
        let plan_service = PlanService::new(
            Box::new(DefaultCatalogDisplay::<SparkCatalogObjectDisplay>::default()),
            Box::new(SparkPlanFormatter),
        );
        let spark = Arc::new(
            SparkSession::try_new(
                info.session_id.clone(),
                info.user_id.clone(),
                SparkSessionOptions {
                    execution_heartbeat_interval: Duration::from_secs(
                        self.config.spark.execution_heartbeat_interval_secs,
                    ),
                    reattach_timeout: Duration::from_secs(self.config.spark.reattach_timeout_secs),
                },
            )
            .map_err(|e| internal_datafusion_err!("{e}"))?,
        );
        let config_service = SessionConfigService::new(spark.clone());
        // Seed the DataFusion `execution.time_zone` from the resolved Spark session timezone at
        // session creation. `SparkSession::try_new` sets `spark.sql.session.timeZone` to the
        // system timezone, but nothing otherwise copies it into `SessionConfig`; without this
        // seed a session that never calls `conf.set` leaves `execution.time_zone = None`, so
        // Parquet schema inference treats a non-UTC server as UTC. `handle_config_set` and
        // `handle_config_unset` keep the two in sync thereafter.
        let session_timezone = config_time_zone(
            &spark
                .plan_config()
                .map_err(|e| internal_datafusion_err!("{e}"))?
                .session_timezone,
        )?;
        let mut config = config;
        config.options_mut().execution.time_zone = Some(session_timezone);
        Ok(config
            .with_extension(Arc::new(plan_service))
            .with_extension(spark)
            .with_extension(Arc::new(config_service))
            .with_extension(Arc::new(ClientUserDefinedTypes::new())))
    }

    fn mutate_state(
        &self,
        builder: SessionStateBuilder,
        _info: &ServerSessionInfo,
    ) -> Result<SessionStateBuilder> {
        Ok(builder)
    }

    fn mutate_runtime_env(
        &self,
        builder: RuntimeEnvBuilder,
        _info: &ServerSessionInfo,
    ) -> Result<RuntimeEnvBuilder> {
        Ok(builder)
    }
}

/// Creates the session manager of a Spark Connect server, whose sessions execute plans with job
/// runners from `job_runners`.
pub fn create_spark_session_manager(
    config: Arc<AppConfig>,
    runtime: RuntimeHandle,
    resources: ServerResources,
    job_runners: Box<dyn SessionJobRunnerFactory>,
    system: &mut ActorSystem,
) -> SparkResult<SessionManager> {
    let mutator = Box::new(SparkSessionMutator::new(Arc::clone(&config)));
    let sessions = Box::new(ServerSessionFactory::try_new(
        Arc::clone(&config),
        runtime.clone(),
        resources,
        mutator,
    )?);
    Ok(create_session_manager(
        &config,
        runtime,
        sessions,
        job_runners,
        system,
    )?)
}
