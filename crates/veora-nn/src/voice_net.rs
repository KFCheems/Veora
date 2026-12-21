//! `VoiceDnaNet` & portable `.vvoice` Neural Voice DNA Capsule codec (~62 KB per voice).
//!
//! Replaces 60 MB PyTorch checkpoints + 120 MB FAISS indices with a compact, CRC32-verified,
//! pure-Rust neural vocal-tract model trained on-device in under one second on CPU.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::tensor::{silu, silu_grad, AdamWState, LayerNorm1D, LinearLayer, Rng64};
use crate::NnError;

pub const VOICE_IN_DIM: usize = 18;
pub const VOICE_HIDDEN: usize = 64;
pub const VOICE_BARK_BINS: usize = 64;
pub const VOICE_GLOTTAL_DIM: usize = 4;

pub const VVOICE_MAGIC: [u8; 8] = *b"VEORAVOX";
pub const VVOICE_VERSION: u32 = 1;
pub const VVOICE_HEADER_SIZE: usize = 24;

/// A single supervised acoustic frame extracted from a voice sample for on-device distillation.
#[derive(Debug, Clone)]
pub struct TrainingFrame {
    /// `[log_f0_norm, loudness_norm, voiced_flag, tilt_norm, vowel_cepstrum[14]]`.
    pub input: [f32; VOICE_IN_DIM],
    /// Target 64-bin Bark-warped log-magnitude vocal-tract envelope.
    pub target_bark_env: [f32; VOICE_BARK_BINS],
    /// Target glottal fingerprint `[hnr_01, tilt_norm, brightness_01, breath_ratio_01]`.
    pub target_glottal: [f32; VOICE_GLOTTAL_DIM],
}

/// Pitch- and vowel-conditioned residual MLP modeling a singer's vocal-tract DNA.
#[derive(Debug, Clone)]
pub struct VoiceDnaNet {
    pub in_proj: LinearLayer,
    pub ln1: LayerNorm1D,
    pub res1: LinearLayer,
    pub ln2: LayerNorm1D,
    pub res2: LinearLayer,
    pub env_head: LinearLayer,
    pub glottal_head: LinearLayer,
}

impl VoiceDnaNet {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            in_proj: LinearLayer::xavier(VOICE_IN_DIM, VOICE_HIDDEN, &mut rng),
            ln1: LayerNorm1D::new(VOICE_HIDDEN),
            res1: LinearLayer::xavier(VOICE_HIDDEN, VOICE_HIDDEN, &mut rng),
            ln2: LayerNorm1D::new(VOICE_HIDDEN),
            res2: LinearLayer::xavier(VOICE_HIDDEN, VOICE_HIDDEN, &mut rng),
            env_head: LinearLayer::xavier(VOICE_HIDDEN, VOICE_BARK_BINS, &mut rng),
            glottal_head: LinearLayer::xavier(VOICE_HIDDEN, VOICE_GLOTTAL_DIM, &mut rng),
        }
    }

    pub fn param_count(&self) -> usize {
        self.in_proj.param_count()
            + self.ln1.param_count()
            + self.res1.param_count()
            + self.ln2.param_count()
            + self.res2.param_count()
            + self.env_head.param_count()
            + self.glottal_head.param_count()
    }

    pub fn forward(&self, x: &[f32; VOICE_IN_DIM]) -> ([f32; VOICE_BARK_BINS], [f32; VOICE_GLOTTAL_DIM]) {
        let mut z1 = [0.0_f32; VOICE_HIDDEN];
        let mut xh1 = [0.0_f32; VOICE_HIDDEN];
        let mut n1 = [0.0_f32; VOICE_HIDDEN];
        let mut h1 = [0.0_f32; VOICE_HIDDEN];
        self.in_proj.forward(x, &mut z1);
        self.ln1.forward(&z1, &mut xh1, &mut n1);
        for i in 0..VOICE_HIDDEN {
            h1[i] = silu(n1[i]);
        }

        let mut z2 = [0.0_f32; VOICE_HIDDEN];
        let mut xh2 = [0.0_f32; VOICE_HIDDEN];
        let mut n2 = [0.0_f32; VOICE_HIDDEN];
        let mut h2 = [0.0_f32; VOICE_HIDDEN];
        self.res1.forward(&h1, &mut z2);
        self.ln2.forward(&z2, &mut xh2, &mut n2);
        for i in 0..VOICE_HIDDEN {
            h2[i] = silu(n2[i]);
        }

        let mut r2 = [0.0_f32; VOICE_HIDDEN];
        self.res2.forward(&h2, &mut r2);
        for i in 0..VOICE_HIDDEN {
            r2[i] += h1[i];
        }

        let mut env = [0.0_f32; VOICE_BARK_BINS];
        let mut glottal = [0.0_f32; VOICE_GLOTTAL_DIM];
        self.env_head.forward(&r2, &mut env);
        self.glottal_head.forward(&r2, &mut glottal);
        (env, glottal)
    }

    pub fn to_weights_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        self.in_proj.copy_to(&mut out);
        self.ln1.copy_to(&mut out);
        self.res1.copy_to(&mut out);
        self.ln2.copy_to(&mut out);
        self.res2.copy_to(&mut out);
        self.env_head.copy_to(&mut out);
        self.glottal_head.copy_to(&mut out);
        out
    }

    pub fn from_weights_slice(src: &[f32]) -> Result<Self, NnError> {
        let mut net = Self::new(1);
        let expected = net.param_count();
        if src.len() != expected {
            return Err(NnError::Format(format!(
                "weight count mismatch: got {}, expected {expected}",
                src.len()
            )));
        }
        let mut c = 0usize;
        let ok = net.in_proj.load_from(src, &mut c)
            && net.ln1.load_from(src, &mut c)
            && net.res1.load_from(src, &mut c)
            && net.ln2.load_from(src, &mut c)
            && net.res2.load_from(src, &mut c)
            && net.env_head.load_from(src, &mut c)
            && net.glottal_head.load_from(src, &mut c);
        if !ok {
            return Err(NnError::Format("truncated VoiceDnaNet weights".into()));
        }
        Ok(net)
    }

    /// Train `VoiceDnaNet` using exact reverse-mode backprop + mini-batch AdamW + smoothness loss.
    /// Returns `(initial_epoch_loss, final_epoch_loss)`.
    pub fn train_dataset(&mut self, samples: &[TrainingFrame], epochs: usize, lr: f32) -> (f32, f32) {
        if samples.is_empty() {
            return (0.0, 0.0);
        }
        let n_params = self.param_count();
        let mut adam = AdamWState::new(n_params);
        let mut grads = vec![0.0_f32; n_params];
        let mut indices: Vec<usize> = (0..samples.len()).collect();
        let mut rng = Rng64::new(0xD157_111A_C0DE);

        let batch_size = 32usize.min(samples.len());
        let mut initial_loss = 0.0_f32;
        let mut final_loss = 0.0_f32;

        // Scratch activation buffers (zero alloc inside hot loops).
        let mut z1 = [0.0_f32; VOICE_HIDDEN];
        let mut xh1 = [0.0_f32; VOICE_HIDDEN];
        let mut n1 = [0.0_f32; VOICE_HIDDEN];
        let mut h1 = [0.0_f32; VOICE_HIDDEN];
        let mut z2 = [0.0_f32; VOICE_HIDDEN];
        let mut xh2 = [0.0_f32; VOICE_HIDDEN];
        let mut n2 = [0.0_f32; VOICE_HIDDEN];
        let mut h2 = [0.0_f32; VOICE_HIDDEN];
        let mut r2 = [0.0_f32; VOICE_HIDDEN];
        let mut env = [0.0_f32; VOICE_BARK_BINS];
        let mut glottal = [0.0_f32; VOICE_GLOTTAL_DIM];

        let mut d_env = [0.0_f32; VOICE_BARK_BINS];
        let mut d_glo = [0.0_f32; VOICE_GLOTTAL_DIM];
        let mut d_r2_a = [0.0_f32; VOICE_HIDDEN];
        let mut d_r2_b = [0.0_f32; VOICE_HIDDEN];
        let mut d_r2 = [0.0_f32; VOICE_HIDDEN];
        let mut d_h2 = [0.0_f32; VOICE_HIDDEN];
        let mut d_n2 = [0.0_f32; VOICE_HIDDEN];
        let mut d_z2 = [0.0_f32; VOICE_HIDDEN];
        let mut d_h1_skip = [0.0_f32; VOICE_HIDDEN];
        let mut d_h1 = [0.0_f32; VOICE_HIDDEN];
        let mut d_n1 = [0.0_f32; VOICE_HIDDEN];
        let mut d_z1 = [0.0_f32; VOICE_HIDDEN];
        let mut d_x = [0.0_f32; VOICE_IN_DIM];

        // Split lengths mirroring `to_weights_vec` for disjoint mutable gradient views.
        let l_in_w = self.in_proj.w.len();
        let l_in_b = self.in_proj.b.len();
        let l_ln1_g = self.ln1.gamma.len();
        let l_ln1_b = self.ln1.beta.len();
        let l_r1_w = self.res1.w.len();
        let l_r1_b = self.res1.b.len();
        let l_ln2_g = self.ln2.gamma.len();
        let l_ln2_b = self.ln2.beta.len();
        let l_r2_w = self.res2.w.len();
        let l_r2_b = self.res2.b.len();
        let l_ev_w = self.env_head.w.len();
        let l_ev_b = self.env_head.b.len();
        let l_gl_w = self.glottal_head.w.len();
        let _ = n_params;

        for epoch in 0..epochs.max(1) {
            // Fisher-Yates shuffle.
            for i in (1..indices.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                indices.swap(i, j);
            }
            // Cosine learning-rate decay.
            let prog = epoch as f32 / epochs.max(1) as f32;
            let cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

            let mut epoch_loss = 0.0_f32;
            for chunk in indices.chunks(batch_size) {
                grads.fill(0.0);
                let inv_bs = 1.0 / chunk.len() as f32;
                let (g_in_w, rest) = grads.split_at_mut(l_in_w);
                let (g_in_b, rest) = rest.split_at_mut(l_in_b);
                let (g_ln1_g, rest) = rest.split_at_mut(l_ln1_g);
                let (g_ln1_b, rest) = rest.split_at_mut(l_ln1_b);
                let (g_r1_w, rest) = rest.split_at_mut(l_r1_w);
                let (g_r1_b, rest) = rest.split_at_mut(l_r1_b);
                let (g_ln2_g, rest) = rest.split_at_mut(l_ln2_g);
                let (g_ln2_b, rest) = rest.split_at_mut(l_ln2_b);
                let (g_r2_w, rest) = rest.split_at_mut(l_r2_w);
                let (g_r2_b, rest) = rest.split_at_mut(l_r2_b);
                let (g_ev_w, rest) = rest.split_at_mut(l_ev_w);
                let (g_ev_b, rest) = rest.split_at_mut(l_ev_b);
                let (g_gl_w, g_gl_b) = rest.split_at_mut(l_gl_w);

                for &si in chunk {
                    let s = &samples[si];
                    // Forward pass keeping activations.
                    self.in_proj.forward(&s.input, &mut z1);
                    let (inv1, _) = self.ln1.forward(&z1, &mut xh1, &mut n1);
                    for i in 0..VOICE_HIDDEN {
                        h1[i] = silu(n1[i]);
                    }
                    self.res1.forward(&h1, &mut z2);
                    let (inv2, _) = self.ln2.forward(&z2, &mut xh2, &mut n2);
                    for i in 0..VOICE_HIDDEN {
                        h2[i] = silu(n2[i]);
                    }
                    self.res2.forward(&h2, &mut r2);
                    for i in 0..VOICE_HIDDEN {
                        r2[i] += h1[i];
                    }
                    self.env_head.forward(&r2, &mut env);
                    self.glottal_head.forward(&r2, &mut glottal);

                    // Loss = Bark envelope MSE + gentle spectral smoothness + glottal MSE.
                    let mut loss = 0.0_f32;
                    let inv_b = 1.0 / VOICE_BARK_BINS as f32;
                    for k in 0..VOICE_BARK_BINS {
                        let diff = env[k] - s.target_bark_env[k];
                        loss += diff * diff * inv_b;
                        d_env[k] = 2.0 * diff * inv_b * inv_bs;
                    }
                    let smooth_w = 0.04 * inv_b;
                    for k in 0..(VOICE_BARK_BINS - 1) {
                        let d_pred = env[k + 1] - env[k];
                        let d_tgt = s.target_bark_env[k + 1] - s.target_bark_env[k];
                        let dd = d_pred - d_tgt;
                        loss += smooth_w * dd * dd;
                        let g = 2.0 * smooth_w * dd * inv_bs;
                        d_env[k] -= g;
                        d_env[k + 1] += g;
                    }
                    let glo_w = 0.65 / VOICE_GLOTTAL_DIM as f32;
                    for k in 0..VOICE_GLOTTAL_DIM {
                        let diff = glottal[k] - s.target_glottal[k];
                        loss += glo_w * diff * diff;
                        d_glo[k] = 2.0 * glo_w * diff * inv_bs;
                    }
                    epoch_loss += loss;

                    // Reverse-mode backward pass.
                    self.env_head.backward(&r2, &d_env, g_ev_w, g_ev_b, &mut d_r2_a);
                    self.glottal_head.backward(&r2, &d_glo, g_gl_w, g_gl_b, &mut d_r2_b);
                    for i in 0..VOICE_HIDDEN {
                        d_r2[i] = d_r2_a[i] + d_r2_b[i];
                    }
                    self.res2.backward(&h2, &d_r2, g_r2_w, g_r2_b, &mut d_h2);
                    for i in 0..VOICE_HIDDEN {
                        d_n2[i] = d_h2[i] * silu_grad(n2[i]);
                    }
                    self.ln2.backward(&xh2, inv2, &d_n2, g_ln2_g, g_ln2_b, &mut d_z2);
                    self.res1.backward(&h1, &d_z2, g_r1_w, g_r1_b, &mut d_h1_skip);
                    for i in 0..VOICE_HIDDEN {
                        d_h1[i] = d_h1_skip[i] + d_r2[i];
                        d_n1[i] = d_h1[i] * silu_grad(n1[i]);
                    }
                    self.ln1.backward(&xh1, inv1, &d_n1, g_ln1_g, g_ln1_b, &mut d_z1);
                    self.in_proj.backward(&s.input, &d_z1, g_in_w, g_in_b, &mut d_x);
                }

                // Pack weights, apply AdamW step, unpack back.
                let mut params = self.to_weights_vec();
                adam.step_params(&mut params, &grads, cur_lr, 1.0e-4);
                if let Ok(updated) = Self::from_weights_slice(&params) {
                    *self = updated;
                }
            }

            let mean_loss = epoch_loss / samples.len() as f32;
            if epoch == 0 {
                initial_loss = mean_loss;
            }
            final_loss = mean_loss;
        }

        (initial_loss, final_loss)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceDnaMetadata {
    pub star_id: String,
    pub name: String,
    pub color: String,
    pub brightness_x: f32,
    pub register_y: f32,
    pub median_midi: Option<f32>,
    pub tessitura_spread: f32,
    pub centroid_hz: f32,
    pub natural_vibrato_hz: f32,
    pub natural_vibrato_cents: f32,
    pub mean_hnr: f32,
    pub formant_scale: f32,
    pub training_loss_initial: f32,
    pub training_loss_final: f32,
    pub trained_frames: usize,
    pub cepstral_env: Vec<f32>,
}

/// Complete portable `.vvoice` Neural Voice DNA Capsule (~62 KB).
#[derive(Debug, Clone)]
pub struct VoiceDnaCapsule {
    pub meta: VoiceDnaMetadata,
    pub net: VoiceDnaNet,
}

impl VoiceDnaCapsule {
    /// Encode to compact binary `.vvoice` format with CRC32 integrity verification.
    pub fn encode_vvoice(&self) -> Result<Vec<u8>, NnError> {
        let meta_bytes = serde_json::to_vec(&self.meta)?;
        let weights = self.net.to_weights_vec();
        let weight_bytes_len = weights.len() * 4;

        let mut payload = Vec::with_capacity(meta_bytes.len() + weight_bytes_len);
        payload.extend_from_slice(&meta_bytes);
        for &w in &weights {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let crc = crc32fast::hash(&payload);

        let mut out = Vec::with_capacity(VVOICE_HEADER_SIZE + payload.len());
        out.extend_from_slice(&VVOICE_MAGIC);
        out.extend_from_slice(&VVOICE_VERSION.to_le_bytes());
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(weights.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode_vvoice(bytes: &[u8]) -> Result<Self, NnError> {
        if bytes.len() < VVOICE_HEADER_SIZE {
            return Err(NnError::Format("vvoice file smaller than 24-byte header".into()));
        }
        if bytes[0..8] != VVOICE_MAGIC {
            return Err(NnError::Format("invalid VEORAVOX magic bytes".into()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != VVOICE_VERSION {
            return Err(NnError::Format(format!("unsupported vvoice version {version}")));
        }
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let weight_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let stored_crc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());

        let payload = &bytes[VVOICE_HEADER_SIZE..];
        let expected_len = json_len
            .checked_add(weight_count.checked_mul(4).ok_or_else(|| NnError::Format("weight size overflow".into()))?)
            .ok_or_else(|| NnError::Format("payload overflow".into()))?;
        if payload.len() != expected_len {
            return Err(NnError::Format(format!(
                "vvoice payload length mismatch: {} != {expected_len}",
                payload.len()
            )));
        }
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != stored_crc {
            return Err(NnError::Integrity(format!(
                "vvoice CRC32 mismatch: expected {stored_crc:#x}, got {actual_crc:#x}"
            )));
        }

        let meta: VoiceDnaMetadata = serde_json::from_slice(&payload[..json_len])?;
        let w_bytes = &payload[json_len..];
        let mut weights = Vec::with_capacity(weight_count);
        for chunk in w_bytes.as_chunks::<4>().0 {
            weights.push(f32::from_le_bytes(*chunk));
        }
        let net = VoiceDnaNet::from_weights_slice(&weights)?;
        Ok(Self { meta, net })
    }

    /// Atomic save (`.tmp` + `sync_all` + `rename`).
    pub fn save_to_file(&self, path: &Path) -> Result<usize, NnError> {
        let encoded = self.encode_vvoice()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("vvoice.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&encoded)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        Ok(encoded.len())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, NnError> {
        let mut f = File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Self::decode_vvoice(&buf)
    }
}

/// Build 4 deterministic pre-trained physical vocal-tract archetype `VoiceDnaCapsule`s.
pub fn builtin_neural_archetypes() -> Vec<VoiceDnaCapsule> {
    struct ArchetypeSpec {
        id: &'static str,
        name: &'static str,
        color: &'static str,
        x: f32,
        y: f32,
        median_midi: f32,
        centroid: f32,
        vib_hz: f32,
        hnr: f32,
        formant_scale: f32,
        tilt: f32,
    }
    let specs: &[ArchetypeSpec] = &[
        ArchetypeSpec { id: "archetype-crystal-soprano", name: "Crystal Soprano", color: "#46d6c9", x: 0.78, y: 0.82, median_midi: 70.0, centroid: 3850.0, vib_hz: 5.6, hnr: 0.82, formant_scale: 1.14, tilt: 0.25 },
        ArchetypeSpec { id: "archetype-velvet-alto", name: "Velvet Alto", color: "#f0a34b", x: 0.36, y: 0.48, median_midi: 59.0, centroid: 2150.0, vib_hz: 5.2, hnr: 0.86, formant_scale: 0.96, tilt: -0.32 },
        ArchetypeSpec { id: "archetype-obsidian-baritone", name: "Obsidian Baritone", color: "#9b7bf7", x: 0.24, y: 0.18, median_midi: 49.0, centroid: 1520.0, vib_hz: 4.8, hnr: 0.88, formant_scale: 0.82, tilt: -0.64 },
        ArchetypeSpec { id: "archetype-airy-whisper", name: "Airy Whisper", color: "#e8647c", x: 0.84, y: 0.34, median_midi: 61.0, centroid: 4200.0, vib_hz: 4.4, hnr: 0.46, formant_scale: 1.05, tilt: 0.55 },
    ];

    let mut out = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        let (id, name, color, x, y, midi, centroid, vib, hnr, formant_scale, tilt) = (
            sp.id, sp.name, sp.color, sp.x, sp.y, sp.median_midi, sp.centroid, sp.vib_hz, sp.hnr, sp.formant_scale, sp.tilt,
        );
        let mut bark = [0.0_f32; VOICE_BARK_BINS];
        for (k, slot) in bark.iter_mut().enumerate() {
            let kf = k as f32;
            let f1 = 10.0 + (1.0 - y) * 5.0;
            let f2 = 24.0 + x * 10.0;
            let f3 = 38.0 + x * 8.0;
            let g1 = (-((kf - f1) / 4.2).powi(2)).exp() * 1.15;
            let g2 = (-((kf - f2) / 6.0).powi(2)).exp() * 0.85;
            let g3 = (-((kf - f3) / 7.0).powi(2)).exp() * (0.55 + x * 0.3);
            let sl = (kf / VOICE_BARK_BINS as f32 - 0.5) * tilt;
            *slot = g1 + g2 + g3 + sl;
        }
        let mean = bark.iter().sum::<f32>() / VOICE_BARK_BINS as f32;
        for v in &mut bark {
            *v -= mean;
        }

        // Train archetype network lightly so neural heads smoothly embody its vocal-tract DNA.
        let mut frames = Vec::with_capacity(24);
        let mut rng = Rng64::new(0xA1C4_E779 + idx as u64 * 97);
        for _ in 0..24 {
            let mut input = [0.0_f32; VOICE_IN_DIM];
            input[0] = ((midi + rng.next_uniform(-5.0, 5.0) - 56.0) / 16.0).clamp(-1.5, 1.5);
            input[1] = rng.next_uniform(0.25, 0.85);
            input[2] = 1.0;
            input[3] = tilt + rng.next_uniform(-0.15, 0.15);
            for slot in input.iter_mut().skip(4) {
                *slot = rng.next_uniform(-0.35, 0.35);
            }
            frames.push(TrainingFrame {
                input,
                target_bark_env: bark,
                target_glottal: [hnr, tilt, x, 1.0 - hnr],
            });
        }
        let mut net = VoiceDnaNet::new(0xB007_1000 + idx as u64 * 13);
        let (l0, l1) = net.train_dataset(&frames, 18, 0.014);

        out.push(VoiceDnaCapsule {
            meta: VoiceDnaMetadata {
                star_id: id.to_string(),
                name: name.to_string(),
                color: color.to_string(),
                brightness_x: x,
                register_y: y,
                median_midi: Some(midi),
                tessitura_spread: 6.0,
                centroid_hz: centroid,
                natural_vibrato_hz: vib,
                natural_vibrato_cents: 16.0,
                mean_hnr: hnr,
                formant_scale,
                training_loss_initial: l0,
                training_loss_final: l1,
                trained_frames: frames.len(),
                cepstral_env: bark.to_vec(),
            },
            net,
        });
    }
    out
}
