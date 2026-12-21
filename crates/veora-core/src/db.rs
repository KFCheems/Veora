use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};

use crate::scene::LivingScene;
use crate::types::{
    CrashRecoveryInfo, ModelRecord, PipelineConfig, ProjectSummary, ReferenceVocalInfo,
    StageArtifacts, StageCheckpointRow,
};
use crate::CoreError;

/// SQLite WAL crash-recoverable state store (`PRAGMA synchronous=FULL`).
pub struct StateDb {
    conn: Mutex<Connection>,
}

impl StateDb {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;

             CREATE TABLE IF NOT EXISTS projects (
                 project_id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 source_name TEXT NOT NULL,
                 source_path TEXT NOT NULL,
                 config_json TEXT NOT NULL,
                 reference_json TEXT,
                 artifacts_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS pipeline_jobs (
                 job_id TEXT PRIMARY KEY,
                 project_id TEXT NOT NULL,
                 status TEXT NOT NULL,
                 current_stage TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
             );

             CREATE TABLE IF NOT EXISTS stage_checkpoints (
                 project_id TEXT NOT NULL,
                 stage_id TEXT NOT NULL,
                 input_fingerprint TEXT NOT NULL,
                 output_manifest_json TEXT NOT NULL,
                 elapsed_ms INTEGER NOT NULL,
                 backend_used TEXT NOT NULL,
                 committed_at TEXT NOT NULL,
                 PRIMARY KEY(project_id, stage_id),
                 FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
             );

             CREATE TABLE IF NOT EXISTS models (
                 model_id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 kind TEXT NOT NULL,
                 weight_path TEXT NOT NULL,
                 index_path TEXT,
                 sha256 TEXT NOT NULL,
                 sample_rate INTEGER,
                 version TEXT,
                 valid INTEGER NOT NULL,
                 note TEXT NOT NULL,
                 imported_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS app_settings (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS living_scenes (
                 scene_id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 scene_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn upsert_project(&self, project: &ProjectSummary) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO projects (project_id, title, source_name, source_path, config_json, reference_json, artifacts_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(project_id) DO UPDATE SET
               title = excluded.title,
               source_name = excluded.source_name,
               source_path = excluded.source_path,
               config_json = excluded.config_json,
               reference_json = excluded.reference_json,
               artifacts_json = excluded.artifacts_json,
               updated_at = excluded.updated_at",
            params![
                project.project_id,
                project.title,
                project.source_name,
                project.source_path,
                serde_json::to_string(&project.config)?,
                project
                    .reference_vocal
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                serde_json::to_string(&project.artifacts)?,
                now,
            ],
        )?;
        Ok(())
    }

    pub fn get_project(&self, project_id: &str) -> Result<Option<ProjectSummary>, CoreError> {
        let conn = self.conn.lock().unwrap();
        type ProjectRow = (
            String,
            String,
            String,
            String,
            String,
            Option<String>,
            String,
            String,
        );
        let row: Option<ProjectRow> =
            conn.query_row(
                "SELECT project_id, title, source_name, source_path, config_json, reference_json, artifacts_json, updated_at
                 FROM projects WHERE project_id = ?1",
                params![project_id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                    ))
                },
            )
            .optional()?;

        let Some((pid, title, source_name, source_path, cfg_j, ref_j, art_j, updated_at)) = row
        else {
            return Ok(None);
        };

        let mut stmt = conn.prepare(
            "SELECT project_id, stage_id, input_fingerprint, output_manifest_json, elapsed_ms, backend_used, committed_at
             FROM stage_checkpoints WHERE project_id = ?1 ORDER BY committed_at ASC",
        )?;
        let checkpoints = stmt
            .query_map(params![pid], |r| {
                Ok(StageCheckpointRow {
                    project_id: r.get(0)?,
                    stage_id: r.get(1)?,
                    input_fingerprint: r.get(2)?,
                    output_manifest_json: r.get(3)?,
                    elapsed_ms: r.get::<_, i64>(4)? as u64,
                    backend_used: r.get(5)?,
                    committed_at: r.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let config: PipelineConfig = serde_json::from_str(&cfg_j)?;
        let reference_vocal: Option<ReferenceVocalInfo> =
            ref_j.as_deref().map(serde_json::from_str).transpose()?;
        let artifacts: StageArtifacts = serde_json::from_str(&art_j)?;

        Ok(Some(ProjectSummary {
            project_id: pid,
            title,
            source_name,
            source_path,
            config,
            reference_vocal,
            artifacts,
            checkpoints,
            updated_at,
        }))
    }

    pub fn latest_project_id(&self) -> Result<Option<String>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let id = conn
            .query_row(
                "SELECT project_id FROM projects ORDER BY updated_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(id)
    }

    pub fn list_referenced_blob_hashes(&self) -> Result<HashSet<String>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let mut set = HashSet::new();
        let mut stmt = conn.prepare("SELECT reference_json, artifacts_json FROM projects")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, Option<String>>(0)?, r.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (ref_j, art_j) = row?;
            if let Some(rj) = ref_j {
                if let Ok(info) = serde_json::from_str::<ReferenceVocalInfo>(&rj) {
                    set.insert(info.blob_hash);
                }
            }
            if let Ok(art) = serde_json::from_str::<StageArtifacts>(&art_j) {
                for h in [
                    art.ingest_blob,
                    art.raw_vocal_blob,
                    art.backing_blob,
                    art.lead_dry_blob,
                    art.harmony_blob,
                    art.converted_vocal_blob,
                    art.master_blob,
                ]
                .into_iter()
                .flatten()
                {
                    set.insert(h);
                }
            }
        }
        let mut s_stmt = conn.prepare("SELECT scene_json FROM living_scenes")?;
        let s_rows = s_stmt.query_map([], |r| r.get::<_, String>(0))?;
        for row in s_rows {
            if let Ok(sc) = serde_json::from_str::<LivingScene>(&row?) {
                for h in [
                    sc.artifacts.ingest_blob,
                    sc.artifacts.raw_vocal_blob,
                    sc.artifacts.backing_blob,
                    sc.artifacts.lead_dry_blob,
                    sc.artifacts.harmony_bed_blob,
                ]
                .into_iter()
                .flatten()
                {
                    set.insert(h);
                }
                for star in &sc.stars {
                    if let Some(ref rh) = star.reference_blob {
                        set.insert(rh.clone());
                    }
                }
                for actor in &sc.actors {
                    for tile in &actor.tiles {
                        if let Some(ref bh) = tile.blob_hash {
                            set.insert(bh.clone());
                        }
                    }
                }
            }
        }
        Ok(set)
    }

    pub fn record_job_state(
        &self,
        job_id: &str,
        project_id: &str,
        status: &str,
        current_stage: &str,
    ) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO pipeline_jobs (job_id, project_id, status, current_stage, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(job_id) DO UPDATE SET
               status = excluded.status,
               current_stage = excluded.current_stage,
               updated_at = excluded.updated_at",
            params![job_id, project_id, status, current_stage, now],
        )?;
        Ok(())
    }

    pub fn commit_checkpoint(
        &self,
        project_id: &str,
        stage_id: &str,
        fingerprint: &str,
        manifest_json: &str,
        elapsed_ms: u64,
        backend_used: &str,
    ) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO stage_checkpoints
             (project_id, stage_id, input_fingerprint, output_manifest_json, elapsed_ms, backend_used, committed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(project_id, stage_id) DO UPDATE SET
               input_fingerprint = excluded.input_fingerprint,
               output_manifest_json = excluded.output_manifest_json,
               elapsed_ms = excluded.elapsed_ms,
               backend_used = excluded.backend_used,
               committed_at = excluded.committed_at",
            params![
                project_id,
                stage_id,
                fingerprint,
                manifest_json,
                elapsed_ms as i64,
                backend_used,
                now
            ],
        )?;
        Ok(())
    }

    pub fn get_checkpoint(
        &self,
        project_id: &str,
        stage_id: &str,
    ) -> Result<Option<StageCheckpointRow>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT project_id, stage_id, input_fingerprint, output_manifest_json, elapsed_ms, backend_used, committed_at
                 FROM stage_checkpoints WHERE project_id = ?1 AND stage_id = ?2",
                params![project_id, stage_id],
                |r| {
                    Ok(StageCheckpointRow {
                        project_id: r.get(0)?,
                        stage_id: r.get(1)?,
                        input_fingerprint: r.get(2)?,
                        output_manifest_json: r.get(3)?,
                        elapsed_ms: r.get::<_, i64>(4)? as u64,
                        backend_used: r.get(5)?,
                        committed_at: r.get(6)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Detect any jobs left in `running` state after a crash/power loss, mark them `interrupted`,
    /// and return actionable recovery descriptors with committed checkpoints.
    pub fn detect_and_mark_interrupted_jobs(&self) -> Result<Vec<CrashRecoveryInfo>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT j.job_id, j.project_id, p.title, j.current_stage, j.updated_at
             FROM pipeline_jobs j
             JOIN projects p ON p.project_id = j.project_id
             WHERE j.status = 'running'",
        )?;
        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut out = Vec::new();
        for (job_id, project_id, title, last_stage, updated_at) in rows {
            conn.execute(
                "UPDATE pipeline_jobs SET status = 'interrupted' WHERE job_id = ?1",
                params![job_id],
            )?;
            let mut cs = conn.prepare(
                "SELECT stage_id FROM stage_checkpoints WHERE project_id = ?1 ORDER BY committed_at ASC",
            )?;
            let completed_stages = cs
                .query_map(params![project_id], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            out.push(CrashRecoveryInfo {
                job_id,
                project_id,
                project_title: title,
                last_stage,
                completed_stages,
                updated_at,
            });
        }
        Ok(out)
    }

    pub fn clear_interrupted_job(&self, job_id: &str) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE pipeline_jobs SET status = 'dismissed' WHERE job_id = ?1",
            params![job_id],
        )?;
        Ok(())
    }

    pub fn upsert_model(&self, model: &ModelRecord) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO models (model_id, name, kind, weight_path, index_path, sha256, sample_rate, version, valid, note, imported_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(model_id) DO UPDATE SET
               name = excluded.name,
               kind = excluded.kind,
               weight_path = excluded.weight_path,
               index_path = excluded.index_path,
               sha256 = excluded.sha256,
               sample_rate = excluded.sample_rate,
               version = excluded.version,
               valid = excluded.valid,
               note = excluded.note,
               imported_at = excluded.imported_at",
            params![
                model.model_id,
                model.name,
                model.kind,
                model.weight_path,
                model.index_path,
                model.sha256,
                model.sample_rate.map(|v| v as i64),
                model.version,
                if model.valid { 1 } else { 0 },
                model.note,
                model.imported_at,
            ],
        )?;
        Ok(())
    }

    pub fn list_models(&self) -> Result<Vec<ModelRecord>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT model_id, name, kind, weight_path, index_path, sha256, sample_rate, version, valid, note, imported_at
             FROM models ORDER BY imported_at DESC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ModelRecord {
                    model_id: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    weight_path: r.get(3)?,
                    index_path: r.get(4)?,
                    sha256: r.get(5)?,
                    sample_rate: r.get::<_, Option<i64>>(6)?.map(|v| v as u32),
                    version: r.get(7)?,
                    valid: r.get::<_, i64>(8)? != 0,
                    note: r.get(9)?,
                    imported_at: r.get(10)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_setting(&self, key: &str) -> Result<Option<String>, CoreError> {
        let conn = self.conn.lock().unwrap();
        Ok(conn
            .query_row(
                "SELECT value FROM app_settings WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn upsert_living_scene(&self, scene: &LivingScene) -> Result<(), CoreError> {
        let conn = self.conn.lock().unwrap();
        let now = Utc::now().to_rfc3339();
        let json = serde_json::to_string(scene)?;
        conn.execute(
            "INSERT INTO living_scenes (scene_id, title, scene_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(scene_id) DO UPDATE SET
               title = excluded.title,
               scene_json = excluded.scene_json,
               updated_at = excluded.updated_at",
            params![scene.scene_id, scene.title, json, now],
        )?;
        Ok(())
    }

    pub fn get_living_scene(&self, scene_id: &str) -> Result<Option<LivingScene>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let json: Option<String> = conn
            .query_row(
                "SELECT scene_json FROM living_scenes WHERE scene_id = ?1",
                params![scene_id],
                |r| r.get(0),
            )
            .optional()?;
        json.as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(Into::into)
    }

    pub fn latest_living_scene_id(&self) -> Result<Option<String>, CoreError> {
        let conn = self.conn.lock().unwrap();
        let id = conn
            .query_row(
                "SELECT scene_id FROM living_scenes ORDER BY updated_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(id)
    }
}
