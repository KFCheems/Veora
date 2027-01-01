import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  Database,
  Download,
  FolderOpen,
  Layers,
  Mic,
  MicOff,
  Plus,
  Search,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";

import type {
  AbAuditionWindowBundle,
  AutonomousProgressEvent,
  CharacterAssetCard,
  CommunityDownloadOutcome,
  CurationConfig,
  DatasetCurationOutcome,
  DefectKind,
  DiagnosticState,
  ExportBitDepth,
  FallbackPolicy,
  HuntTier,
  LoudnessPreset,
  LyricLine,
  MasterExportResult,
  ParsedLyrics,
  DelaySyncMode,
  StudioHarmonyMode,
  StudioMixProfile,
  StudioSessionSnapshot,
  VocalBackingRemixResult,
  ModelTier,
  NeuralDiagnosticsReport,
  NeuralNodeConfig,
  NeuralNodeStatus,
  NeuralTrainJobStatus,
  QuickPatchOutcome,
  SpectralMatchReport,
  StemAuditionWindow,
  SurgicalPatchRequest,
  BatchAutoPatchResult,
  BatchCoverQueueItem,
  BatchCoverQueueOutcome,
  SurgicalPatchResult,
  TrainPollOutcome,
  VaultHealthReport,
  VocalDefect,
  VocalQualityReport,
  AutonomousCoverOutcome,
  ConfigureLocalOnnxPayload,
  CoverArchiveRequest,
  DuetCoverOutcome,
  DuetCoverRequest,
  DuetRoutingMode,
  AutonomousDuetOutcome,
  AutonomousDuetRequest,
  CoverArchiveResult,
  LiveVcChunkResult,
  LocalOnnxCtcAlignResult,
  LocalOnnxExecutionProvider,
  LocalOnnxStatus,
  VoiceHuntPlan,
  WaveformPeaks,
  WaveformPitchOverlay,
} from "../types";

export type StudioModeTab = "qc_patch" | "curate" | "hunter";

interface Props {
  initialTab?: StudioModeTab;
  hasActiveScene: boolean;
  onImportVvoice?: (path: string) => void;
  onToast: (msg: string, err?: boolean) => void;
  onClose: () => void;
}

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const midiToNoteLabel = (midi: number): string => {
  if (!Number.isFinite(midi) || midi <= 0) return "--";
  const rounded = Math.round(midi);
  const name = NOTE_NAMES[((rounded % 12) + 12) % 12];
  const octave = Math.floor(rounded / 12) - 1;
  return `${name}${octave}`;
};

const DEFECT_LABEL: Record<DefectKind, string> = {
  hard_clip: "削波爆音",
  octave_jump: "八度破音",
  sibilance_spike: "刺耳齿音",
  voicing_dropout: "断声撕裂",
};

const HUNT_TIER_LABEL: Record<HuntTier, string> = {
  l1_local_vault_hit: "L1 · 本地角色资产库秒命中",
  l1_community_model_hit: "L1 · 社区音模检索命中",
  l2_zero_shot_audition: "L2 · 零样本秒出试听通道",
  l3_autonomous_sourcing_and_train: "L3 · 全网寻声 → 提纯 → 自训闭环",
};

const LOUDNESS_PRESETS: { id: LoudnessPreset; label: string }[] = [
  { id: "spotify", label: "Spotify (-14 LUFS / -1.0 dBTP)" },
  { id: "apple_music", label: "Apple Music (-16 LUFS / -1.0 dBTP)" },
  { id: "bilibili", label: "Bilibili (-14 LUFS / -1.0 dBTP)" },
  { id: "club", label: "Club (-11 LUFS / -0.8 dBTP)" },
];

function fmtBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function fmtSec(sec: number): string {
  const m = Math.floor(Math.max(0, sec) / 60);
  const s = Math.max(0, sec) - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}

function findLyricForWindow(
  lyrics: ParsedLyrics | null,
  startSec: number,
  endSec: number
): LyricLine | null {
  if (!lyrics || lyrics.lines.length === 0) return null;
  let best: LyricLine | null = null;
  let bestOv = 0;
  for (const line of lyrics.lines) {
    const ov = Math.max(0, Math.min(endSec, line.end_sec) - Math.max(startSec, line.start_sec));
    if (ov > bestOv) {
      bestOv = ov;
      best = line;
    }
  }
  if (best) return best;
  const mid = 0.5 * (startSec + endSec);
  let nearest: LyricLine | null = null;
  let nearestDist = 1.5;
  for (const line of lyrics.lines) {
    const dist = mid < line.start_sec ? line.start_sec - mid : mid > line.end_sec ? mid - line.end_sec : 0;
    if (dist <= nearestDist) {
      nearestDist = dist;
      nearest = line;
    }
  }
  return nearest;
}

export function ThreeModeStudioDrawer({
  initialTab = "qc_patch",
  hasActiveScene,
  onImportVvoice,
  onToast,
  onClose,
}: Props) {
  const [tab, setTab] = useState<StudioModeTab>(initialTab);

  // Mode 1: QC & Surgical Patch
  const [vocalPath, setVocalPath] = useState("");
  const [mode1BackingPath, setMode1BackingPath] = useState("");
  const [abWithBacking, setAbWithBacking] = useState(true);
  const [remixVocalGainDb, setRemixVocalGainDb] = useState(0);
  const [remixBackingGainDb, setRemixBackingGainDb] = useState(0);
  const [remixReverbWet, setRemixReverbWet] = useState(0.12);
  const [remixHarmonyMode, setRemixHarmonyMode] = useState<StudioHarmonyMode>("off");
  const [remixHarmonyGainDb, setRemixHarmonyGainDb] = useState(-9);
  const [remixBreathControl, setRemixBreathControl] = useState(0);
  const [remixCompAmount, setRemixCompAmount] = useState(0.35);
  const [remixPresenceDb, setRemixPresenceDb] = useState(0);
  const [remixPlosiveGuard, setRemixPlosiveGuard] = useState(0);
  const [remixDeesserAmount, setRemixDeesserAmount] = useState(0.35);
  const [remixStereoDoubler, setRemixStereoDoubler] = useState(0);
  const [remixDelayThrow, setRemixDelayThrow] = useState(0);
  const [remixDelayMs, setRemixDelayMs] = useState(260);
  const [remixDelaySyncMode, setRemixDelaySyncMode] = useState<
    "free_ms" | "eighth" | "dotted_eighth" | "quarter"
  >("dotted_eighth");
  const [remixMidSidePocket, setRemixMidSidePocket] = useState(true);
  const [remixLockBackingKey, setRemixLockBackingKey] = useState(true);
  const [remixPocketDepthDb, setRemixPocketDepthDb] = useState(2.4);
  const [remixVocalRider, setRemixVocalRider] = useState(0);
  const [remixVocalWarmth, setRemixVocalWarmth] = useState(0);
  const [remixVocalTuner, setRemixVocalTuner] = useState(0);
  const [remixVocalDeharsh, setRemixVocalDeharsh] = useState(0);
  const [remixVocalFormant, setRemixVocalFormant] = useState(0);
  const [remixMixProfile, setRemixMixProfile] = useState<StudioMixProfile>("custom");
  const [remixRefTonePath, setRemixRefTonePath] = useState("");
  const [remixRefToneStrength, setRemixRefToneStrength] = useState(0.65);
  const [remixAlignRefVocalPath, setRemixAlignRefVocalPath] = useState("");
  const [remixBusy, setRemixBusy] = useState(false);
  const [remixResult, setRemixResult] = useState<VocalBackingRemixResult | null>(null);
  const [capsulePath, setCapsulePath] = useState("");
  const [qcBusy, setQcBusy] = useState(false);
  const [qcReport, setQcReport] = useState<VocalQualityReport | null>(null);
  const [mode1LyricsPath, setMode1LyricsPath] = useState("");
  const [mode1Lyrics, setMode1Lyrics] = useState<ParsedLyrics | null>(null);
  const [duetLyricsPath, setDuetLyricsPath] = useState("");
  const [selectedDefectId, setSelectedDefectId] = useState<number | null>(null);
  const [patchBusy, setPatchBusy] = useState(false);
  const [patchResult, setPatchResult] = useState<SurgicalPatchResult | null>(null);
  const [batchPatchResult, setBatchPatchResult] = useState<BatchAutoPatchResult | null>(null);
  const [patchedOutPath, setPatchedOutPath] = useState<string>("");
  const [patchHistory, setPatchHistory] = useState<
    { path: string; label: string; report: VocalQualityReport }[]
  >([]);
  const [historyIdx, setHistoryIdx] = useState<number>(-1);
  const [vocalPeaks, setVocalPeaks] = useState<WaveformPeaks | null>(null);
  const [vocalPitchOverlay, setVocalPitchOverlay] = useState<WaveformPitchOverlay | null>(null);
  const [showPitchOverlay, setShowPitchOverlay] = useState<boolean>(true);
  const PITCH_BRUSH_POINTS = 32;
  const [waveTool, setWaveTool] = useState<"select" | "brush">("select");
  const [pitchBrush, setPitchBrush] = useState<number[]>(() => Array(PITCH_BRUSH_POINTS).fill(0));
  const [dragRange, setDragRange] = useState<{ startSec: number; endSec: number } | null>(null);
  const canvasDragRef = useRef<{
    mode: "select" | "brush";
    anchorX: number;
    anchorSec: number;
    moved: boolean;
  } | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const abSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const abBackingSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const abBuffersRef = useRef<{
    a: AudioBuffer | null;
    b: AudioBuffer | null;
    backing?: AudioBuffer | null;
    backingKey?: string;
    aLufs?: number;
    bLufs?: number;
    matchGainBDb?: number;
    startedAt: number;
    offset: number;
  }>({
    a: null,
    b: null,
    backing: null,
    backingKey: "",
    startedAt: 0,
    offset: 0,
  });
  const [abPlaying, setAbPlaying] = useState<"a" | "b" | null>(null);
  const [abBlind, setAbBlind] = useState(false);
  const [abBlindSwap, setAbBlindSwap] = useState(false);
  const [abRevealed, setAbRevealed] = useState(false);
  const [abLufsMatched, setAbLufsMatched] = useState(true);
  const [abLufsInfo, setAbLufsInfo] = useState<{ aLufs: number; bLufs: number; matchGainBDb: number } | null>(null);
  const [abLoading, setAbLoading] = useState(false);
  const [patchReq, setPatchReq] = useState<SurgicalPatchRequest>({
    start_sec: 0,
    end_sec: 0.5,
    crossfade_ms: 80,
    pitch_shift_semitones: 0,
    deess_amount: 0,
    declip_strength: 0.85,
    gain_db: -2.0,
    resynth_with_voice: false,
    protect: 0.42,
    formant_shift: 1.0,
  });

  // Mode 2: Batch Curate
  const [curateInputs, setCurateInputs] = useState<string[]>([]);
  const [curateVoiceName, setCurateVoiceName] = useState("NewVoice");
  const [curateOutDir, setCurateOutDir] = useState("");
  const [forgeVvoice, setForgeVvoice] = useState(true);
  const [curateAutoBwe, setCurateAutoBwe] = useState(false);
  const [curateCfg, setCurateCfg] = useState<CurationConfig>({
    min_slice_sec: 1.5,
    max_slice_sec: 8.0,
    min_snr_db: 10.0,
    min_voiced_ratio: 0.3,
    max_peak_dbfs: -0.2,
    min_speaker_similarity: 0.72,
    separate_vocals: false,
    dereverb_lead: false,
    deduplicate_slices: true,
    dedup_similarity_threshold: 0.96,
  });
  const [curateBusy, setCurateBusy] = useState(false);
  const [curateOutcome, setCurateOutcome] = useState<DatasetCurationOutcome | null>(null);
  const [playingSlicePath, setPlayingSlicePath] = useState<string | null>(null);
  const [loadingSlicePath, setLoadingSlicePath] = useState<string | null>(null);
  const [markedExcludePaths, setMarkedExcludePaths] = useState<string[]>([]);
  const [pruneBusy, setPruneBusy] = useState(false);
  const sliceSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const [trainEpochs, setTrainEpochs] = useState(200);
  const [trainBusy, setTrainBusy] = useState(false);
  const [trainJob, setTrainJob] = useState<NeuralTrainJobStatus | null>(null);
  const [trainAutoPoll, setTrainAutoPoll] = useState(true);
  const trainPollInFlightRef = useRef(false);

  // Mode 3: Voice Hunter & Vault
  const [huntPrompt, setHuntPrompt] = useState("让弦卷心唱《Idol》");
  const [huntRefPath, setHuntRefPath] = useState("");
  const [allowOnline, setAllowOnline] = useState(false);
  const [huntBusy, setHuntBusy] = useState(false);
  const [huntPlan, setHuntPlan] = useState<VoiceHuntPlan | null>(null);
  const [autoSongPath, setAutoSongPath] = useState("");
  const [autoOutDir, setAutoOutDir] = useState("");
  const [autoRawSources, setAutoRawSources] = useState<string[]>([]);
  const [allowPublicSourcing, setAllowPublicSourcing] = useState(false);
  const [autoPreDereverb, setAutoPreDereverb] = useState(false);
  const [autoHarmonyMode, setAutoHarmonyMode] = useState<StudioHarmonyMode>("off");
  const [autoHarmonyGainDb, setAutoHarmonyGainDb] = useState(-9);
  const [autoBreathControl, setAutoBreathControl] = useState(0);
  const [autoCompAmount, setAutoCompAmount] = useState(0.35);
  const [autoPlosiveGuard, setAutoPlosiveGuard] = useState(0);
  const [autoDeesserAmount, setAutoDeesserAmount] = useState(0.35);
  const [autoMixProfile, setAutoMixProfile] = useState<StudioMixProfile>("custom");
  const [allowAutoTrain, setAllowAutoTrain] = useState(true);
  const [autoBusy, setAutoBusy] = useState(false);
  const [downloadingRepo, setDownloadingRepo] = useState<string | null>(null);
  const [autoOutcome, setAutoOutcome] = useState<AutonomousCoverOutcome | null>(null);
  const [stemWin, setStemWin] = useState<StemAuditionWindow | null>(null);
  const [stemLoading, setStemLoading] = useState(false);
  const [stemPlaying, setStemPlaying] = useState(false);
  const [activeStem, setActiveStem] = useState<"master" | "vocal" | "backing">("master");
  const [stemLufsMatched, setStemLufsMatched] = useState(true);
  const stemCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stemNodesRef = useRef<{
    master?: { src: AudioBufferSourceNode; gain: GainNode };
    vocal?: { src: AudioBufferSourceNode; gain: GainNode };
    backing?: { src: AudioBufferSourceNode; gain: GainNode };
  }>({});
  const stemBuffersRef = useRef<{
    master: AudioBuffer | null;
    vocal: AudioBuffer | null;
    backing: AudioBuffer | null;
  }>({ master: null, vocal: null, backing: null });
  const [vaultAssets, setVaultAssets] = useState<CharacterAssetCard[]>([]);
  const [vaultHealth, setVaultHealth] = useState<VaultHealthReport | null>(null);
  const [vaultHealthBusy, setVaultHealthBusy] = useState(false);
  const [editingAssetId, setEditingAssetId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editAliases, setEditAliases] = useState("");
  const [editIndexPath, setEditIndexPath] = useState("");
  const [vaultActionBusy, setVaultActionBusy] = useState(false);
  const [regName, setRegName] = useState("");
  const [regAliases, setRegAliases] = useState("");
  const [regModelPath, setRegModelPath] = useState("");
  const [regTier, setRegTier] = useState<ModelTier>("studio_rvc_v2");
  const [batchQueueCharacter, setBatchQueueCharacter] = useState("弦卷心");
  const [batchQueueItems, setBatchQueueItems] = useState<BatchCoverQueueItem[]>([]);
  const [batchQueueOutDir, setBatchQueueOutDir] = useState("");
  const [batchQueuePreset, setBatchQueuePreset] = useState<LoudnessPreset | "none">("spotify");
  const [batchQueueBusy, setBatchQueueBusy] = useState(false);
  const [batchQueueCancelling, setBatchQueueCancelling] = useState(false);
  const [batchQueueOutcome, setBatchQueueOutcome] = useState<BatchCoverQueueOutcome | null>(null);
  const [duetInputMode, setDuetInputMode] = useState<"auto" | "stems">("auto");
  const [duetSongPath, setDuetSongPath] = useState("");
  const [duetCharA, setDuetCharA] = useState("");
  const [duetCharB, setDuetCharB] = useState("");
  const [duetVocalA, setDuetVocalA] = useState("");
  const [duetVocalB, setDuetVocalB] = useState("");
  const [duetBacking, setDuetBacking] = useState("");
  const [duetOutDir, setDuetOutDir] = useState("");
  const [duetMode, setDuetMode] = useState<DuetRoutingMode>("alternating_phrases");
  const [duetPanWidth, setDuetPanWidth] = useState(0.35);
  const [duetBusy, setDuetBusy] = useState(false);
  const [duetOutcome, setDuetOutcome] = useState<DuetCoverOutcome | null>(null);

  // Studio Neural Node Bridge status, diagnostics & live stage events
  const [nodeStatus, setNodeStatus] = useState<NeuralNodeStatus | null>(null);
  const [nodeDiag, setNodeDiag] = useState<NeuralDiagnosticsReport | null>(null);
  const [diagBusy, setDiagBusy] = useState(false);
  const [nodeExpanded, setNodeExpanded] = useState(false);
  const [nodeBusy, setNodeBusy] = useState(false);
  const [mode2Events, setMode2Events] = useState<AutonomousProgressEvent[]>([]);
  const [mode3Events, setMode3Events] = useState<AutonomousProgressEvent[]>([]);
  const [nodeCfg, setNodeCfg] = useState<NeuralNodeConfig>({
    endpoint_url: "http://127.0.0.1:18480",
    api_token: null,
    timeout_secs: 300,
    fallback_policy: "allow_preview_with_warning",
  });

  // Pure-Rust Local ONNX Runtime backend (Mel-Band RoFormer + RMVPE + ContentVec + RVC v2)
  const [onnxStatus, setOnnxStatus] = useState<LocalOnnxStatus | null>(null);
  const [onnxExpanded, setOnnxExpanded] = useState(false);
  const [onnxBusy, setOnnxBusy] = useState(false);
  const [onnxForm, setOnnxForm] = useState<ConfigureLocalOnnxPayload>({
    enabled: false,
    ort_dylib_path: null,
    separator_model_path: null,
    rmvpe_model_path: null,
    contentvec_model_path: null,
    rvc_model_path: null,
    rvc_index_path: null,
    rvc_index_rate: 0.5,
    session_pool_max_mb: 2048,
    prefer_fp16: true,
    bwe_model_path: null,
    bwe_sample_rate: 48000,
    ctc_align_model_path: null,
    ctc_vocab_path: null,
    execution_provider: "auto",
  });
  const [ctcPlainTextOpen, setCtcPlainTextOpen] = useState(false);
  const [ctcPlainText, setCtcPlainText] = useState("");
  const [ctcAlignBusy, setCtcAlignBusy] = useState(false);
  const [ctcAlignSummary, setCtcAlignSummary] = useState<string | null>(null);
  const [ctcConsonantMask, setCtcConsonantMask] = useState<Array<[number, number]>>([]);
  const [ctcLrcText, setCtcLrcText] = useState<string | null>(null);
  const [ctcAssText, setCtcAssText] = useState<string | null>(null);

  // Mode 1: Realtime Live VC Preview (pure-Rust ring buffer + VAD gate + warm ONNX RVC v2)
  const [liveVcExpanded, setLiveVcExpanded] = useState(false);
  const [liveVcActive, setLiveVcActive] = useState(false);
  const [liveVcVadDb, setLiveVcVadDb] = useState(-42);
  const [liveVcSemitone, setLiveVcSemitone] = useState(0);
  const [liveVcBlockMs, setLiveVcBlockMs] = useState(320);
  const [liveVcVoiceId, setLiveVcVoiceId] = useState<string>("");
  const [liveVcTelemetry, setLiveVcTelemetry] = useState<LiveVcChunkResult | null>(null);
  const liveVcRef = useRef<{
    stream: MediaStream | null;
    ctx: AudioContext | null;
    proc: ScriptProcessorNode | null;
    src: MediaStreamAudioSourceNode | null;
    acc: Float32Array;
    accLen: number;
    inFlight: boolean;
    nextPlayTime: number;
    active: boolean;
  }>({
    stream: null,
    ctx: null,
    proc: null,
    src: null,
    acc: new Float32Array(0),
    accLen: 0,
    inFlight: false,
    nextPlayTime: 0,
    active: false,
  });

  // Mode 1/3 Master Export & Streaming Loudness Presets + Cover Archive ZIP Exporter
  const [masterPreset, setMasterPreset] = useState<LoudnessPreset>("spotify");
  const [masterFormat, setMasterFormat] = useState<ExportBitDepth>("flac24");
  const [masterExportBusy, setMasterExportBusy] = useState(false);
  const [masterExportResult, setMasterExportResult] = useState<MasterExportResult | null>(null);
  const [archiveBusy, setArchiveBusy] = useState(false);
  const [archiveResult, setArchiveResult] = useState<CoverArchiveResult | null>(null);

  // Local session snapshot persistence & auto-recovery across restarts
  const [sessionHydrated, setSessionHydrated] = useState(false);
  const [sessionSavedAtMs, setSessionSavedAtMs] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const snap = await invoke<StudioSessionSnapshot | null>("load_studio_session_snapshot");
        if (cancelled) return;
        if (snap) {
          if (snap.active_tab === "qc_patch" || snap.active_tab === "curate" || snap.active_tab === "hunter") {
            setTab(snap.active_tab);
          }
          setVocalPath(snap.vocal_path || "");
          setMode1BackingPath(snap.mode1_backing_path || "");
          setCapsulePath(snap.capsule_path || "");
          setPatchedOutPath(snap.patched_out_path || "");
          setRemixVocalGainDb(snap.remix_vocal_gain_db ?? 0);
          setRemixBackingGainDb(snap.remix_backing_gain_db ?? 0);
          setRemixReverbWet(snap.remix_reverb_wet ?? 0.12);
          setRemixHarmonyMode(snap.remix_harmony_mode ?? "off");
          setRemixHarmonyGainDb(snap.remix_harmony_gain_db ?? -9);
          if (snap.master_preset) setMasterPreset(snap.master_preset);
          if (snap.master_format) setMasterFormat(snap.master_format);
          setCurateInputs(Array.isArray(snap.curate_inputs) ? snap.curate_inputs : []);
          if (snap.curate_voice_name) setCurateVoiceName(snap.curate_voice_name);
          setCurateOutDir(snap.curate_out_dir || "");
          setForgeVvoice(snap.forge_vvoice ?? true);
          setCurateCfg((prev) => ({ ...prev, dereverb_lead: snap.curate_dereverb_lead ?? false }));
          if (snap.train_epochs) setTrainEpochs(snap.train_epochs);
          if (snap.hunt_prompt) setHuntPrompt(snap.hunt_prompt);
          setHuntRefPath(snap.hunt_ref_path || "");
          setAutoSongPath(snap.auto_song_path || "");
          setAutoOutDir(snap.auto_out_dir || "");
          setAutoRawSources(Array.isArray(snap.auto_raw_sources) ? snap.auto_raw_sources : []);
          setAllowOnline(snap.allow_online ?? false);
          setAllowPublicSourcing(snap.allow_public_sourcing ?? false);
          setAllowAutoTrain(snap.allow_auto_train ?? true);
          setAutoPreDereverb(snap.auto_pre_dereverb ?? false);
          setAutoHarmonyMode(snap.auto_harmony_mode ?? "off");
          setAutoHarmonyGainDb(snap.auto_harmony_gain_db ?? -9);
          if (snap.batch_queue_character) setBatchQueueCharacter(snap.batch_queue_character);
          setBatchQueueItems(Array.isArray(snap.batch_queue_items) ? snap.batch_queue_items : []);
          setBatchQueueOutDir(snap.batch_queue_out_dir || "");
          if (snap.batch_queue_preset) setBatchQueuePreset(snap.batch_queue_preset);
          setSessionSavedAtMs(snap.saved_at_unix_ms || null);
        }
      } catch {
        // Non-fatal: start with clean default workbench state
      } finally {
        if (!cancelled) setSessionHydrated(true);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!sessionHydrated) return;
    const timer = window.setTimeout(() => {
      const snapshot: StudioSessionSnapshot = {
        schema_version: 1,
        saved_at_unix_ms: Date.now(),
        active_tab: tab,
        vocal_path: vocalPath,
        mode1_backing_path: mode1BackingPath,
        capsule_path: capsulePath,
        patched_out_path: patchedOutPath,
        remix_vocal_gain_db: remixVocalGainDb,
        remix_backing_gain_db: remixBackingGainDb,
        remix_reverb_wet: remixReverbWet,
        remix_harmony_mode: remixHarmonyMode,
        remix_harmony_gain_db: remixHarmonyGainDb,
        master_preset: masterPreset,
        master_format: masterFormat,
        curate_inputs: curateInputs,
        curate_voice_name: curateVoiceName,
        curate_out_dir: curateOutDir,
        forge_vvoice: forgeVvoice,
        curate_dereverb_lead: curateCfg.dereverb_lead,
        train_epochs: trainEpochs,
        hunt_prompt: huntPrompt,
        hunt_ref_path: huntRefPath,
        auto_song_path: autoSongPath,
        auto_out_dir: autoOutDir,
        auto_raw_sources: autoRawSources,
        allow_online: allowOnline,
        allow_public_sourcing: allowPublicSourcing,
        allow_auto_train: allowAutoTrain,
        auto_pre_dereverb: autoPreDereverb,
        auto_harmony_mode: autoHarmonyMode,
        auto_harmony_gain_db: autoHarmonyGainDb,
        batch_queue_character: batchQueueCharacter,
        batch_queue_items: batchQueueItems,
        batch_queue_out_dir: batchQueueOutDir,
        batch_queue_preset: batchQueuePreset,
      };
      invoke<StudioSessionSnapshot>("save_studio_session_snapshot", { snapshot })
        .then((saved) => setSessionSavedAtMs(saved.saved_at_unix_ms))
        .catch(() => {});
    }, 600);
    return () => window.clearTimeout(timer);
  }, [
    sessionHydrated,
    tab,
    vocalPath,
    mode1BackingPath,
    capsulePath,
    patchedOutPath,
    remixVocalGainDb,
    remixBackingGainDb,
    remixReverbWet,
    remixHarmonyMode,
    remixHarmonyGainDb,
    masterPreset,
    masterFormat,
    curateInputs,
    curateVoiceName,
    curateOutDir,
    forgeVvoice,
    curateCfg.dereverb_lead,
    trainEpochs,
    huntPrompt,
    huntRefPath,
    autoSongPath,
    autoOutDir,
    autoRawSources,
    allowOnline,
    allowPublicSourcing,
    allowAutoTrain,
    autoPreDereverb,
    autoHarmonyMode,
    autoHarmonyGainDb,
    batchQueueCharacter,
    batchQueueItems,
    batchQueueOutDir,
    batchQueuePreset,
  ]);

  const resetStudioSession = async () => {
    try {
      await invoke("clear_studio_session_snapshot");
      setVocalPath("");
      setMode1BackingPath("");
      setCapsulePath("");
      setPatchedOutPath("");
      setRemixVocalGainDb(0);
      setRemixBackingGainDb(0);
      setRemixReverbWet(0.12);
      setRemixHarmonyMode("off");
      setRemixHarmonyGainDb(-9);
      setCurateInputs([]);
      setCurateVoiceName("NewVoice");
      setCurateOutDir("");
      setAutoSongPath("");
      setAutoOutDir("");
      setAutoRawSources([]);
      setAutoHarmonyMode("off");
      setAutoHarmonyGainDb(-9);
      setBatchQueueItems([]);
      setBatchQueueOutDir("");
      setSessionSavedAtMs(null);
      onToast("已清空本地三态会话快照");
    } catch (e) {
      onToast(`清空会话快照失败: ${e}`, true);
    }
  };

  const runMasterExport = async (sourcePath: string, defaultBase: string) => {
    if (!sourcePath.trim()) {
      onToast("请先准备可导出的成品母带或精修干声", true);
      return;
    }
    const ext = masterFormat === "flac24" ? "flac" : "wav";
    const filterName = masterFormat === "flac24" ? "24-bit FLAC Lossless" : "Studio WAV";
    const picked = await save({
      defaultPath: `${defaultBase}_${masterPreset}.${ext}`,
      filters: [{ name: filterName, extensions: [ext] }],
    });
    if (!picked) return;
    setMasterExportBusy(true);
    try {
      const res = await invoke<MasterExportResult>("export_master_with_preset", {
        request: {
          input_path: sourcePath,
          output_path: picked,
          format: masterFormat,
          preset: masterPreset,
          target_lufs_override: null,
          true_peak_ceiling_override: null,
          target_sample_rate: null,
          reference_match_path: remixRefTonePath.trim() ? remixRefTonePath.trim() : null,
          reference_match_strength: remixRefToneStrength,
        },
      });
      setMasterExportResult(res);
      onToast(
        `母带导出完成 (${res.format.toUpperCase()} · ${fmtBytes(res.file_size_bytes)})：${res.qc.after_lufs.toFixed(1)} LUFS / ${res.qc.after_true_peak_dbtp.toFixed(2)} dBTP`,
        !res.qc.compliant
      );
    } catch (e) {
      onToast(`母带导出失败: ${e}`, true);
    } finally {
      setMasterExportBusy(false);
    }
  };

  const runCoverArchiveExport = async (partial: Omit<CoverArchiveRequest, "output_dir">) => {
    setArchiveBusy(true);
    try {
      const selectedDir = await open({
        directory: true,
        multiple: false,
        title: "选择工程归档与 ZIP 战报导出目录",
      });
      if (typeof selectedDir !== "string" || !selectedDir.trim()) return;
      const res = await invoke<CoverArchiveResult>("export_cover_archive_cmd", {
        request: {
          ...partial,
          lyrics_lrc: partial.lyrics_lrc ?? ctcLrcText,
          lyrics_ass: partial.lyrics_ass ?? ctcAssText,
          output_dir: selectedDir,
          create_zip: true,
        },
      });
      setArchiveResult(res);
      onToast(
        `工程归档已导出：${res.stems.length} 轨分轨 + JSON/MD 战报` +
          (res.lyrics_ass_path ? " + 卡拉OK .ASS" : "") +
          (res.zip_size_bytes ? ` · ZIP ${fmtBytes(res.zip_size_bytes)}` : "")
      );
    } catch (e) {
      onToast(`工程归档打包失败: ${e}`, true);
    } finally {
      setArchiveBusy(false);
    }
  };

  const computeLufsMatchGainDb = (refLufs?: number | null, targetLufs?: number | null): number => {
    if (
      refLufs == null ||
      targetLufs == null ||
      !Number.isFinite(refLufs) ||
      !Number.isFinite(targetLufs) ||
      refLufs <= -69.0 ||
      targetLufs <= -69.0
    ) {
      return 0;
    }
    return Math.max(-12, Math.min(12, refLufs - targetLufs));
  };

  const formatFreqHz = (hz: number): string =>
    hz >= 1000 ? `${hz % 1000 === 0 ? hz / 1000 : (hz / 1000).toFixed(1)}k` : `${Math.round(hz)}`;

  const renderSpectralDiffHud = (report: SpectralMatchReport) => {
    if (!report.bands || report.bands.length === 0) return null;
    const maxScaleDb = 4.0;
    return (
      <div
        style={{
          border: "1px solid rgba(56, 232, 255, 0.22)",
          borderRadius: 6,
          padding: "6px 8px",
          background: "rgba(6, 14, 24, 0.72)",
          display: "flex",
          flexDirection: "column",
          gap: 5,
        }}
      >
        <div
          className="mono"
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 6,
            fontSize: 10,
            color: "var(--ink-secondary)",
          }}
        >
          <span style={{ color: "#8be9ff", fontWeight: 600 }}>
            参考频谱均衡校正 HUD · 9-Band (±4 dB 限幅)
          </span>
          <span>
            强度 {Math.round(report.strength * 100)}% · 峰值{" "}
            {report.max_boost_db >= 0 ? `+${report.max_boost_db.toFixed(1)}` : report.max_boost_db.toFixed(1)} /{" "}
            {report.max_cut_db.toFixed(1)} dB · RMS Δ {report.rms_delta_db.toFixed(1)} dB
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: `repeat(${report.bands.length}, minmax(0, 1fr))`,
            gap: 4,
            alignItems: "center",
          }}
        >
          {report.bands.map((b, idx) => {
            const db = Number.isFinite(b.applied_gain_db) ? Math.max(-maxScaleDb, Math.min(maxScaleDb, b.applied_gain_db)) : 0;
            const pct = Math.min(100, (Math.abs(db) / maxScaleDb) * 100);
            const isBoost = db >= 0;
            return (
              <div
                key={`${b.center_hz}-${idx}`}
                title={`${Math.round(b.center_hz)} Hz: ${db >= 0 ? "+" : ""}${db.toFixed(2)} dB`}
                style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 2 }}
              >
                <span
                  className="mono"
                  style={{
                    fontSize: 9,
                    color: Math.abs(db) < 0.08 ? "var(--ink-muted)" : isBoost ? "#7dffb0" : "#fbbf24",
                  }}
                >
                  {db >= 0 ? `+${db.toFixed(1)}` : db.toFixed(1)}
                </span>
                <div
                  style={{
                    position: "relative",
                    width: "100%",
                    height: 36,
                    borderRadius: 3,
                    background: "rgba(255, 255, 255, 0.04)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      right: 0,
                      top: "50%",
                      height: 1,
                      background: "rgba(255, 255, 255, 0.16)",
                    }}
                  />
                  {isBoost ? (
                    <div
                      style={{
                        position: "absolute",
                        left: "18%",
                        right: "18%",
                        bottom: "50%",
                        height: `${(pct * 0.5).toFixed(1)}%`,
                        borderRadius: "2px 2px 0 0",
                        background: "linear-gradient(180deg, #38e8ff, #7dffb0)",
                      }}
                    />
                  ) : (
                    <div
                      style={{
                        position: "absolute",
                        left: "18%",
                        right: "18%",
                        top: "50%",
                        height: `${(pct * 0.5).toFixed(1)}%`,
                        borderRadius: "0 0 2px 2px",
                        background: "linear-gradient(180deg, #fbbf24, #f97316)",
                      }}
                    />
                  )}
                </div>
                <span className="mono" style={{ fontSize: 9, color: "var(--ink-muted)" }}>
                  {formatFreqHz(b.center_hz)}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const renderMasterExportStrip = (
    sourcePath: string,
    defaultBase: string,
    title: string,
    archiveSpec?: Omit<CoverArchiveRequest, "output_dir">
  ) => (
    <div
      style={{
        border: "1px solid var(--border-subtle)",
        borderRadius: 6,
        padding: "7px 9px",
        background: "rgba(8, 16, 22, 0.52)",
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
        <strong>{title}</strong>
        <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
          BS.1770-4 LUFS + 4x True-Peak
        </span>
      </div>
      <div className="tm-row" style={{ gap: 6, flexWrap: "wrap" }}>
        <select
          value={masterPreset}
          onChange={(e) => setMasterPreset(e.target.value as LoudnessPreset)}
          style={{ fontSize: 11, padding: "4px 6px", flex: 1, minWidth: 165 }}
        >
          {LOUDNESS_PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>
        <select
          value={masterFormat}
          onChange={(e) => setMasterFormat(e.target.value as ExportBitDepth)}
          style={{ fontSize: 11, padding: "4px 6px" }}
        >
          <option value="flac24">24-bit FLAC</option>
          <option value="wav24">24-bit WAV</option>
          <option value="wav32f">32-bit Float WAV</option>
        </select>
        <button
          className="cta-cyan"
          disabled={masterExportBusy || !sourcePath.trim()}
          onClick={() => runMasterExport(sourcePath, defaultBase)}
        >
          <Download size={12} /> {masterExportBusy ? "归一化导出中..." : "一键导出母带"}
        </button>
        {archiveSpec && (
          <button
            disabled={archiveBusy}
            onClick={() => runCoverArchiveExport(archiveSpec)}
            title="一键打包分轨（母带/干声/伴奏/和声）、SHA-256 清单、JSON & Markdown 制作战报为 .zip"
          >
            {archiveBusy ? "打包中..." : "打包工程与战报 (.zip)"}
          </button>
        )}
      </div>
      <div className="tm-row" style={{ gap: 6, flexWrap: "wrap", fontSize: 10.5 }}>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, flex: 1, minWidth: 180 }}>
          参考音色
          <input
            className="veora-input"
            style={{ flex: 1, fontSize: 10, padding: "2px 6px" }}
            value={remixRefTonePath}
            onChange={(e) => setRemixRefTonePath(e.target.value)}
            placeholder="参考母带路径（可选，导出后展示 9-Band 频谱差值 HUD）"
          />
        </label>
        {remixRefTonePath.trim() && (
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            匹配强度 <span className="mono">{Math.round(remixRefToneStrength * 100)}%</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={remixRefToneStrength}
              onChange={(e) => setRemixRefToneStrength(Number(e.target.value))}
              style={{ width: 62 }}
            />
          </label>
        )}
      </div>
      {masterExportResult && (
        <div
          className="mono"
          style={{
            fontSize: 10.5,
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 6,
            color: "var(--ink-secondary)",
          }}
        >
          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "62%" }}>
            {masterExportResult.output_path} ({fmtBytes(masterExportResult.file_size_bytes)})
          </span>
          <span
            className={`tm-badge ${masterExportResult.qc.compliant ? "neon" : ""}`}
            style={{ color: masterExportResult.qc.compliant ? "#7dffb0" : "#fbbf24" }}
          >
            {masterExportResult.qc.before_lufs.toFixed(1)} → {masterExportResult.qc.after_lufs.toFixed(1)} LUFS ·{" "}
            {masterExportResult.qc.after_true_peak_dbtp.toFixed(2)} dBTP{" "}
            {masterExportResult.qc.compliant ? "PASS" : "WARN"}
          </span>
        </div>
      )}
      {masterExportResult?.spectral_match && renderSpectralDiffHud(masterExportResult.spectral_match)}
      {archiveResult && (
        <div
          className="mono"
          style={{
            fontSize: 10.5,
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 6,
            color: "#7dffb0",
          }}
        >
          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "68%" }}>
            归档已就绪: {archiveResult.zip_path ?? archiveResult.archive_dir}
          </span>
          <span>
            {archiveResult.stems.length} 轨 ·{" "}
            {fmtBytes(archiveResult.zip_size_bytes ?? archiveResult.total_stem_bytes)}
          </span>
        </div>
      )}
    </div>
  );

  const runNodeDiagnostics = async () => {
    setDiagBusy(true);
    setNodeExpanded(true);
    try {
      const report = await invoke<NeuralDiagnosticsReport>("diagnose_neural_bridge", {
        urlOverride: nodeCfg.endpoint_url.trim() || null,
        runSyntheticProbe: true,
      });
      setNodeDiag(report);
      onToast(
        report.overall_studio_ready
          ? `神经节点端到端诊断全绿 (${report.health_latency_ms} ms)`
          : report.reachable
          ? `节点在线但部分录音棚能力受限（详见诊断面板）`
          : `节点离线：${report.checks[0]?.detail ?? "连接失败"}`,
        !report.overall_studio_ready
      );
    } catch (e) {
      onToast(`节点自检失败: ${e}`, true);
    } finally {
      setDiagBusy(false);
    }
  };

  const refreshNodeStatus = useCallback(() => {
    invoke<NeuralNodeStatus>("get_neural_bridge_status", { urlOverride: null })
      .then((s) => {
        setNodeStatus(s);
        setNodeCfg((prev) => ({
          ...prev,
          endpoint_url: s.configured_url,
          fallback_policy: s.fallback_policy,
        }));
      })
      .catch(() => undefined);
  }, []);

  const saveAndProbeNode = async () => {
    setNodeBusy(true);
    try {
      const s = await invoke<NeuralNodeStatus>("configure_neural_bridge", { config: nodeCfg });
      setNodeStatus(s);
      onToast(
        s.reachable
          ? `神经节点已连接：${s.health?.device ?? s.configured_url}`
          : `节点离线（${s.fallback_policy === "strict_studio" ? "StrictStudio 硬阻断" : "允许预览降级并告警"}）`,
        !s.reachable && s.fallback_policy === "strict_studio"
      );
    } catch (e) {
      onToast(`保存节点配置失败: ${e}`, true);
    } finally {
      setNodeBusy(false);
    }
  };

  const refreshVault = useCallback(() => {
    invoke<CharacterAssetCard[]>("list_character_assets")
      .then(setVaultAssets)
      .catch(() => undefined);
  }, []);

  const refreshLocalOnnxStatus = useCallback(() => {
    invoke<LocalOnnxStatus>("get_local_onnx_status")
      .then((s) => {
        setOnnxStatus(s);
        setOnnxForm({
          enabled: s.enabled,
          ort_dylib_path: s.ort_dylib_resolved,
          separator_model_path: s.separator_model_path,
          rmvpe_model_path: s.rmvpe_model_path,
          contentvec_model_path: s.contentvec_model_path,
          rvc_model_path: s.rvc_model_path,
          rvc_index_path: s.rvc_index_path ?? null,
          rvc_index_rate: s.rvc_index_rate ?? 0.5,
          session_pool_max_mb: s.session_pool_max_mb ?? 2048,
          prefer_fp16: s.prefer_fp16 ?? true,
          bwe_model_path: s.bwe_model_path ?? null,
          bwe_sample_rate: s.bwe_sample_rate ?? 48000,
          ctc_align_model_path: s.ctc_align_model_path ?? null,
          ctc_vocab_path: s.ctc_vocab_path ?? null,
          execution_provider: s.execution_provider,
        });
      })
      .catch(() => undefined);
  }, []);

  const pickOnnxPath = async (
    field:
      | "ort_dylib_path"
      | "separator_model_path"
      | "rmvpe_model_path"
      | "contentvec_model_path"
      | "rvc_model_path"
      | "rvc_index_path"
      | "bwe_model_path"
      | "ctc_align_model_path"
      | "ctc_vocab_path",
  ) => {
    try {
      const selected = await open({
        multiple: false,
        filters:
          field === "ort_dylib_path"
            ? [{ name: "ONNX Runtime Library", extensions: ["so", "dll", "dylib"] }]
            : field === "rvc_index_path"
              ? [{ name: "RVC Feature Index", extensions: ["veora_index", "npy"] }]
              : field === "ctc_vocab_path"
                ? [{ name: "CTC Vocabulary", extensions: ["json", "txt"] }]
                : [{ name: "ONNX Checkpoint", extensions: ["onnx"] }],
      });
      if (typeof selected === "string" && selected.trim()) {
        setOnnxForm((prev) => ({ ...prev, [field]: selected }));
      }
    } catch (e) {
      onToast(`选择文件失败: ${e}`, true);
    }
  };

  const saveAndProbeLocalOnnx = async () => {
    setOnnxBusy(true);
    try {
      const s = await invoke<LocalOnnxStatus>("configure_local_onnx", { payload: onnxForm });
      setOnnxStatus(s);
      const readyCount = (s.separator_model_ready ? 1 : 0) + (s.rmvpe_model_ready ? 1 : 0);
      onToast(
        s.compiled_in && s.enabled && s.ort_dylib_exists && readyCount > 0
          ? `本地 ONNX 已就绪 (${s.execution_provider.toUpperCase()} · ${readyCount}/2 模型可用)`
          : s.warnings[0] ?? "本地 ONNX 配置已保存",
        !s.compiled_in || (s.enabled && (!s.ort_dylib_exists || readyCount === 0))
      );
    } catch (e) {
      onToast(`保存本地 ONNX 配置失败: ${e}`, true);
    } finally {
      setOnnxBusy(false);
    }
  };

  const clearOnnxSessionPool = async () => {
    setOnnxBusy(true);
    try {
      await invoke("clear_local_onnx_session_pool_cmd");
      refreshLocalOnnxStatus();
      onToast("已清空本地 ONNX 内存会话缓存池并释放显存/内存");
    } catch (e) {
      onToast(`清空 ONNX 缓存池失败: ${e}`, true);
    } finally {
      setOnnxBusy(false);
    }
  };

  const stopLiveVcPreview = useCallback(() => {
    const st = liveVcRef.current;
    st.active = false;
    st.inFlight = false;
    st.accLen = 0;
    if (st.proc) {
      st.proc.onaudioprocess = null;
      try {
        st.proc.disconnect();
      } catch {
        /* ignore */
      }
      st.proc = null;
    }
    if (st.src) {
      try {
        st.src.disconnect();
      } catch {
        /* ignore */
      }
      st.src = null;
    }
    if (st.stream) {
      st.stream.getTracks().forEach((t) => t.stop());
      st.stream = null;
    }
    if (st.ctx) {
      st.ctx.close().catch(() => undefined);
      st.ctx = null;
    }
    setLiveVcActive(false);
    invoke("reset_live_vc_session_cmd").catch(() => undefined);
  }, []);

  useEffect(() => {
    return () => {
      stopLiveVcPreview();
    };
  }, [stopLiveVcPreview]);

  const startLiveVcPreview = async () => {
    if (liveVcRef.current.active) {
      stopLiveVcPreview();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      onToast("当前环境不支持麦克风实时采集 (getUserMedia)", true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      const ctx = new AudioContext({ sampleRate: 48000 });
      const sr = ctx.sampleRate;
      const targetSamples = Math.max(4096, Math.round((sr * liveVcBlockMs) / 1000));
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);

      const st = liveVcRef.current;
      st.stream = stream;
      st.ctx = ctx;
      st.src = src;
      st.proc = proc;
      st.acc = new Float32Array(targetSamples * 2);
      st.accLen = 0;
      st.inFlight = false;
      st.nextPlayTime = ctx.currentTime + 0.05;
      st.active = true;

      const selectedAsset = vaultAssets.find((a) => a.asset_id === liveVcVoiceId) ?? null;
      const rvcModelPath = selectedAsset?.model_path ?? onnxForm.rvc_model_path ?? null;
      const rvcIndexPath = selectedAsset?.index_path ?? onnxForm.rvc_index_path ?? null;

      proc.onaudioprocess = (ev) => {
        if (!st.active) return;
        const input = ev.inputBuffer.getChannelData(0);
        if (st.accLen + input.length > st.acc.length) {
          st.accLen = 0;
        }
        st.acc.set(input, st.accLen);
        st.accLen += input.length;

        if (st.accLen < targetSamples || st.inFlight) return;

        const block = st.acc.slice(0, targetSamples);
        const rem = st.accLen - targetSamples;
        if (rem > 0) {
          st.acc.copyWithin(0, targetSamples, st.accLen);
        }
        st.accLen = rem;
        st.inFlight = true;

        // Encode mono Float32 -> little-endian PCM16 Base64
        const pcmBytes = new Uint8Array(block.length * 2);
        const view = new DataView(pcmBytes.buffer);
        for (let i = 0; i < block.length; i++) {
          const s = Math.max(-1, Math.min(1, block[i]));
          view.setInt16(i * 2, Math.round(s * 32767), true);
        }
        let bin = "";
        for (let i = 0; i < pcmBytes.length; i += 0x8000) {
          bin += String.fromCharCode(...pcmBytes.subarray(i, i + 0x8000));
        }
        const b64 = btoa(bin);

        invoke<LiveVcChunkResult>("process_live_vc_chunk_cmd", {
          payload: {
            audio_pcm16_b64: b64,
            config: {
              sample_rate: sr,
              block_ms: liveVcBlockMs,
              context_ms: Math.max(liveVcBlockMs * 3, 960),
              crossfade_ms: 24,
              vad_threshold_db: liveVcVadDb,
              vad_hangover_ms: 180,
              semitone_shift: liveVcSemitone,
              formant_shift: 0,
              index_rate: onnxForm.rvc_index_rate ?? 0.5,
              rvc_model_path: rvcModelPath,
              rvc_index_path: rvcIndexPath,
              reference_clip_path: null,
              fallback_policy: nodeCfg.fallback_policy,
            },
          },
        })
          .then((res) => {
            if (!st.active || !st.ctx) return;
            setLiveVcTelemetry(res);
            if (!res.skipped_silence && res.audio_pcm16_b64) {
              const rawStr = atob(res.audio_pcm16_b64);
              const nSamples = Math.floor(rawStr.length / 2);
              if (nSamples > 0) {
                const ab = st.ctx.createBuffer(1, nSamples, res.sample_rate);
                const ch = ab.getChannelData(0);
                for (let i = 0; i < nSamples; i++) {
                  const lo = rawStr.charCodeAt(i * 2);
                  const hi = rawStr.charCodeAt(i * 2 + 1);
                  const val = (hi << 8) | lo;
                  ch[i] = (val >= 0x8000 ? val - 0x10000 : val) / 32768;
                }
                const player = st.ctx.createBufferSource();
                player.buffer = ab;
                player.connect(st.ctx.destination);
                const now = st.ctx.currentTime;
                const startAt = Math.max(now + 0.01, st.nextPlayTime);
                player.start(startAt);
                st.nextPlayTime = startAt + ab.duration;
              }
            }
          })
          .catch((err) => {
            onToast(`实时试音失败: ${err}`, true);
            stopLiveVcPreview();
          })
          .finally(() => {
            st.inFlight = false;
          });
      };

      src.connect(proc);
      proc.connect(ctx.destination);
      setLiveVcActive(true);
      onToast("已启动麦克风实时选音色试音（VAD 门控防静音伪影）");
    } catch (e) {
      stopLiveVcPreview();
      onToast(`无法开启麦克风实时试音: ${e}`, true);
    }
  };

  useEffect(() => {
    refreshVault();
    refreshNodeStatus();
    refreshLocalOnnxStatus();
  }, [refreshVault, refreshNodeStatus, refreshLocalOnnxStatus]);

  useEffect(() => {
    let active = true;
    let unlistenFn: (() => void) | null = null;
    listen<AutonomousProgressEvent>("veora://studio-progress", (event) => {
      if (!active) return;
      const p = event.payload;
      if (p.mode.startsWith("mode2")) {
        setMode2Events((prev) => [...prev.slice(-23), p]);
      } else {
        setMode3Events((prev) => [...prev.slice(-23), p]);
      }
    })
      .then((fn) => {
        if (active) {
          unlistenFn = fn;
        } else {
          fn();
        }
      })
      .catch(() => undefined);
    return () => {
      active = false;
      unlistenFn?.();
    };
  }, []);

  const stopAbPlayback = useCallback(() => {
    try {
      abSourceRef.current?.stop();
    } catch {
      // already stopped
    }
    try {
      abBackingSourceRef.current?.stop();
    } catch {
      // already stopped
    }
    abSourceRef.current = null;
    abBackingSourceRef.current = null;
    setAbPlaying(null);
  }, []);

  const stopStemPlayback = useCallback(() => {
    for (const k of ["master", "vocal", "backing"] as const) {
      try {
        stemNodesRef.current[k]?.src.stop();
      } catch {
        // already stopped
      }
    }
    stemNodesRef.current = {};
    setStemPlaying(false);
  }, []);

  const stopSlicePlayback = useCallback(() => {
    try {
      sliceSourceRef.current?.stop();
    } catch {
      // already stopped
    }
    sliceSourceRef.current = null;
    setPlayingSlicePath(null);
  }, []);

  useEffect(() => {
    return () => {
      stopAbPlayback();
      stopStemPlayback();
      stopSlicePlayback();
      audioCtxRef.current?.close().catch(() => undefined);
    };
  }, [stopAbPlayback, stopStemPlayback, stopSlicePlayback]);

  // Mini waveform seek canvas for Mode 3 synchronized multi-stem audition player
  useEffect(() => {
    const canvas = stemCanvasRef.current;
    const peaks = stemWin?.master_peaks;
    if (!canvas || !peaks || peaks.num_bins === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(220, canvas.clientWidth || 380);
    const cssH = 44;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = "rgba(8, 13, 18, 0.85)";
    ctx.fillRect(0, 0, cssW, cssH);

    const bins = peaks.num_bins;
    const barW = Math.max(1, cssW / bins);
    ctx.fillStyle = "rgba(125, 255, 176, 0.55)";
    for (let b = 0; b < bins; b++) {
      const mn = peaks.min_max[b * 2] ?? 0;
      const mx = peaks.min_max[b * 2 + 1] ?? 0;
      const x = (b / bins) * cssW;
      const yTop = (1 - mx) * (cssH * 0.42) + cssH * 0.08;
      const yBot = (1 - mn) * (cssH * 0.42) + cssH * 0.08;
      ctx.fillRect(x, yTop, barW, Math.max(1, yBot - yTop));
    }

    const total = Math.max(0.01, stemWin.total_duration_sec);
    const wx0 = (stemWin.start_sec / total) * cssW;
    const wx1 = (stemWin.end_sec / total) * cssW;
    ctx.fillStyle = "rgba(34, 211, 238, 0.16)";
    ctx.fillRect(wx0, 0, Math.max(2, wx1 - wx0), cssH);
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 1.25;
    ctx.strokeRect(wx0 + 0.5, 0.5, Math.max(2, wx1 - wx0) - 1, cssH - 1);
  }, [stemWin]);

  const computeStemTargetGain = useCallback(
    (stem: "master" | "vocal" | "backing", win: StemAuditionWindow | null, matched: boolean): number => {
      if (!matched || !win || stem === "master") return 1.0;
      const refLufs = win.master_lufs;
      const targetLufs = stem === "vocal" ? win.vocal_lufs : win.backing_lufs;
      const compDb = computeLufsMatchGainDb(refLufs, targetLufs);
      return Math.pow(10, compDb / 20);
    },
    []
  );

  const applyStemSoloGain = useCallback(
    (stem: "master" | "vocal" | "backing", matchedOverride?: boolean) => {
      setActiveStem(stem);
      const ctx = audioCtxRef.current;
      if (!ctx) return;
      const matched = matchedOverride ?? stemLufsMatched;
      const now = ctx.currentTime;
      for (const k of ["master", "vocal", "backing"] as const) {
        const node = stemNodesRef.current[k];
        if (node) {
          const targetGain = k === stem ? computeStemTargetGain(k, stemWin, matched) : 0.0;
          node.gain.gain.setTargetAtTime(targetGain, now, 0.01);
        }
      }
    },
    [computeStemTargetGain, stemLufsMatched, stemWin]
  );

  const loadAndPlayStemsAt = async (
    startSec: number,
    autoPlay = true,
    overrideOutcome?: AutonomousCoverOutcome
  ) => {
    const target = overrideOutcome ?? autoOutcome;
    if (!target) return;
    if (!target.master_mix_path && !target.converted_vocal_path && !target.backing_stem_path) {
      return;
    }
    stopStemPlayback();
    setStemLoading(true);
    try {
      const win = await invoke<StemAuditionWindow>("read_multi_stem_audition_window", {
        masterPath: target.master_mix_path,
        vocalPath: target.converted_vocal_path,
        backingPath: target.backing_stem_path,
        startSec,
        windowSec: 15.0,
        numBins: 240,
      });
      setStemWin(win);
      if (!audioCtxRef.current) {
        audioCtxRef.current = new AudioContext();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      const [mBuf, vBuf, bBuf] = await Promise.all([
        win.master_wav_b64 ? decodeB64Wav(ctx, win.master_wav_b64) : Promise.resolve(null),
        win.vocal_wav_b64 ? decodeB64Wav(ctx, win.vocal_wav_b64) : Promise.resolve(null),
        win.backing_wav_b64 ? decodeB64Wav(ctx, win.backing_wav_b64) : Promise.resolve(null),
      ]);
      stemBuffersRef.current = { master: mBuf, vocal: vBuf, backing: bBuf };

      const initialStem: "master" | "vocal" | "backing" =
        (activeStem === "master" && mBuf) || (activeStem === "vocal" && vBuf) || (activeStem === "backing" && bBuf)
          ? activeStem
          : mBuf
          ? "master"
          : vBuf
          ? "vocal"
          : "backing";
      setActiveStem(initialStem);

      if (autoPlay) {
        const startAt = ctx.currentTime + 0.02;
        const nodes: typeof stemNodesRef.current = {};
        let primarySrc: AudioBufferSourceNode | null = null;
        for (const k of ["master", "vocal", "backing"] as const) {
          const buf = stemBuffersRef.current[k];
          if (!buf) continue;
          const src = ctx.createBufferSource();
          const gain = ctx.createGain();
          src.buffer = buf;
          const initialGain = k === initialStem ? computeStemTargetGain(k, win, stemLufsMatched) : 0.0;
          gain.gain.setValueAtTime(initialGain, startAt);
          src.connect(gain);
          gain.connect(ctx.destination);
          src.start(startAt);
          nodes[k] = { src, gain };
          if (!primarySrc) primarySrc = src;
        }
        if (primarySrc) {
          primarySrc.onended = () => {
            setStemPlaying(false);
            stemNodesRef.current = {};
          };
          stemNodesRef.current = nodes;
          setStemPlaying(true);
        }
      }
    } catch (e) {
      onToast(`加载多轨试听片段失败: ${e}`, true);
    } finally {
      setStemLoading(false);
    }
  };

  // High-DPI Interactive Defect Waveform Canvas renderer
  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas || !qcReport) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(240, canvas.clientWidth || 420);
    const cssH = 96;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Background & center axis
    ctx.fillStyle = "rgba(8, 13, 18, 0.9)";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.strokeStyle = "rgba(125, 255, 176, 0.14)";
    ctx.beginPath();
    ctx.moveTo(0, cssH / 2);
    ctx.lineTo(cssW, cssH / 2);
    ctx.stroke();

    const dur = Math.max(0.01, qcReport.duration_sec);

    // Waveform peak bars
    if (vocalPeaks && vocalPeaks.num_bins > 0) {
      const bins = vocalPeaks.num_bins;
      const barW = Math.max(1, cssW / bins);
      ctx.fillStyle = "rgba(92, 225, 230, 0.68)";
      for (let b = 0; b < bins; b++) {
        const mn = vocalPeaks.min_max[b * 2] ?? 0;
        const mx = vocalPeaks.min_max[b * 2 + 1] ?? 0;
        const x = (b / bins) * cssW;
        const yTop = (1 - mx) * (cssH * 0.44) + cssH * 0.06;
        const yBot = (1 - mn) * (cssH * 0.44) + cssH * 0.06;
        ctx.fillRect(x, yTop, barW, Math.max(1.2, yBot - yTop));
      }
    }

    // Defect red/amber overlay bands
    for (const d of qcReport.defects) {
      const x0 = (d.start_sec / dur) * cssW;
      const w = Math.max(3, ((d.end_sec - d.start_sec) / dur) * cssW);
      const isSel = selectedDefectId === d.id;
      ctx.fillStyle =
        d.kind === "sibilance_spike"
          ? isSel
            ? "rgba(251, 191, 36, 0.55)"
            : "rgba(251, 191, 36, 0.32)"
          : isSel
          ? "rgba(239, 91, 91, 0.58)"
          : "rgba(239, 91, 91, 0.34)";
      ctx.fillRect(x0, 0, w, cssH);
    }

    // F0 pitch contour overlay (golden curve; bright magenta highlight on octave jumps >= 10 st)
    if (showPitchOverlay && vocalPitchOverlay && vocalPitchOverlay.midi_bins.length > 0) {
      const bins = vocalPitchOverlay.midi_bins;
      const span = Math.max(12, vocalPitchOverlay.max_midi - vocalPitchOverlay.min_midi);
      const padY = 8;
      const plotH = cssH - padY * 2;
      const yForMidi = (m: number) =>
        padY + plotH * (1 - Math.min(1, Math.max(0, (m - vocalPitchOverlay.min_midi) / span)));

      ctx.lineWidth = 1.6;
      for (let b = 1; b < bins.length; b++) {
        const prev = bins[b - 1];
        const curr = bins[b];
        if (prev <= 0 || curr <= 0) continue;
        const x0 = ((b - 1) / bins.length) * cssW;
        const x1 = (b / bins.length) * cssW;
        const isJump = Math.abs(curr - prev) >= 10;
        ctx.strokeStyle = isJump ? "rgba(244, 114, 182, 0.95)" : "rgba(251, 191, 36, 0.88)";
        ctx.beginPath();
        ctx.moveTo(x0, yForMidi(prev));
        ctx.lineTo(x1, yForMidi(curr));
        ctx.stroke();
      }

      // Sculpted target F0 preview inside active patch window when Pitch-Brush or semitone shift is active
      const hasBrush = pitchBrush.some((v) => Math.abs(v) > 0.05);
      const hasShift = Math.abs(patchReq.pitch_shift_semitones) > 0.05;
      if ((hasBrush || hasShift) && patchReq.end_sec > patchReq.start_sec + 0.01) {
        const winSpan = patchReq.end_sec - patchReq.start_sec;
        const brushOffsetAt = (tSec: number) => {
          if (!hasBrush || pitchBrush.length === 0) return 0;
          const u = Math.min(1, Math.max(0, (tSec - patchReq.start_sec) / winSpan));
          const pos = u * (pitchBrush.length - 1);
          const i0 = Math.min(pitchBrush.length - 1, Math.floor(pos));
          const i1 = Math.min(pitchBrush.length - 1, i0 + 1);
          const f = pos - i0;
          return pitchBrush[i0] * (1 - f) + pitchBrush[i1] * f;
        };

        let lastX: number | null = null;
        let lastY: number | null = null;
        for (let b = 0; b < bins.length; b++) {
          const origMidi = bins[b];
          const tSec = ((b + 0.5) / bins.length) * dur;
          if (tSec < patchReq.start_sec || tSec > patchReq.end_sec || origMidi <= 0) {
            lastX = null;
            lastY = null;
            continue;
          }
          const delta = patchReq.pitch_shift_semitones + brushOffsetAt(tSec);
          const targetMidi = origMidi + delta;
          const x = (b / bins.length) * cssW;
          const yOrig = yForMidi(origMidi);
          const yTgt = yForMidi(targetMidi);

          if (Math.abs(delta) > 0.2 && b % 2 === 0) {
            ctx.strokeStyle = "rgba(52, 211, 153, 0.35)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(x, yOrig);
            ctx.lineTo(x, yTgt);
            ctx.stroke();
          }

          if (lastX !== null && lastY !== null) {
            ctx.strokeStyle = "#34d399";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(lastX, lastY);
            ctx.lineTo(x, yTgt);
            ctx.stroke();
          }
          lastX = x;
          lastY = yTgt;
        }
      }
    }

    // Active surgical patch window bracket (neon green) or live drag-select preview (cyan)
    const activeStart = dragRange ? dragRange.startSec : patchReq.start_sec;
    const activeEnd = dragRange ? dragRange.endSec : patchReq.end_sec;
    const px0 = (Math.max(0, activeStart) / dur) * cssW;
    const px1 = (Math.min(dur, activeEnd) / dur) * cssW;
    ctx.fillStyle = dragRange
      ? "rgba(34, 211, 238, 0.18)"
      : waveTool === "brush"
      ? "rgba(52, 211, 153, 0.18)"
      : "rgba(125, 255, 176, 0.14)";
    ctx.fillRect(px0, 0, Math.max(2, px1 - px0), cssH);
    ctx.strokeStyle = dragRange ? "#22d3ee" : waveTool === "brush" ? "#34d399" : "#7dffb0";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(px0 + 0.5, 1, Math.max(2, px1 - px0) - 1, cssH - 2);
  }, [
    qcReport,
    vocalPeaks,
    vocalPitchOverlay,
    showPitchOverlay,
    selectedDefectId,
    patchReq.start_sec,
    patchReq.end_sec,
    patchReq.pitch_shift_semitones,
    pitchBrush,
    dragRange,
    waveTool,
  ]);

  const decodeB64Wav = async (ctx: AudioContext, b64: string): Promise<AudioBuffer> => {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return ctx.decodeAudioData(bytes.buffer.slice(0));
  };

  const playAbSide = async (side: "a" | "b") => {
    if (!vocalPath.trim() || !patchedOutPath.trim()) return;
    const realSide: "a" | "b" = abBlind && abBlindSwap ? (side === "a" ? "b" : "a") : side;
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioContext();
    }
    const ctx = audioCtxRef.current;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const backingKey = `${mode1BackingPath.trim()}|${patchReq.start_sec.toFixed(3)}|${patchReq.end_sec.toFixed(3)}`;
    const needsBacking = abWithBacking && mode1BackingPath.trim().length > 0;

    // Lazy-load ±1.0s window WAV slices for instant A/B switching (previous snapshot vs patched + optional synced backing)
    if (
      !abBuffersRef.current.a ||
      !abBuffersRef.current.b ||
      (needsBacking && (!abBuffersRef.current.backing || abBuffersRef.current.backingKey !== backingKey))
    ) {
      setAbLoading(true);
      try {
        const compareBeforePath =
          historyIdx > 0 && patchHistory[historyIdx - 1]
            ? patchHistory[historyIdx - 1].path
            : vocalPath;
        const needAB = !abBuffersRef.current.a || !abBuffersRef.current.b;
        const needBackingFetch =
          needsBacking && (!abBuffersRef.current.backing || abBuffersRef.current.backingKey !== backingKey);

        const [abBundle, backingB64] = await Promise.all([
          needAB
            ? invoke<AbAuditionWindowBundle>("read_ab_audition_window_bundle", {
                aPath: compareBeforePath,
                bPath: patchedOutPath,
                startSec: patchReq.start_sec,
                endSec: patchReq.end_sec,
                padSec: 1.0,
              })
            : Promise.resolve(null),
          needBackingFetch
            ? invoke<string>("read_audio_window_wav_b64", {
                audioPath: mode1BackingPath.trim(),
                startSec: patchReq.start_sec,
                endSec: patchReq.end_sec,
                padSec: 1.0,
              })
            : Promise.resolve(null),
        ]);

        if (abBundle) {
          abBuffersRef.current.a = await decodeB64Wav(ctx, abBundle.a_wav_b64);
          abBuffersRef.current.b = await decodeB64Wav(ctx, abBundle.b_wav_b64);
          abBuffersRef.current.aLufs = abBundle.a_lufs;
          abBuffersRef.current.bLufs = abBundle.b_lufs;
          abBuffersRef.current.matchGainBDb = abBundle.match_gain_b_db;
          setAbLufsInfo({
            aLufs: abBundle.a_lufs,
            bLufs: abBundle.b_lufs,
            matchGainBDb: abBundle.match_gain_b_db,
          });
        }
        if (backingB64) {
          abBuffersRef.current.backing = await decodeB64Wav(ctx, backingB64);
          abBuffersRef.current.backingKey = backingKey;
        }
      } catch (e) {
        onToast(`载入 A/B 试听片段失败: ${e}`, true);
        setAbLoading(false);
        return;
      } finally {
        setAbLoading(false);
      }
    }

    const buf = realSide === "a" ? abBuffersRef.current.a : abBuffersRef.current.b;
    if (!buf) return;

    // Seamless offset handoff when switching mid-playback!
    let offset = 0;
    if (abPlaying !== null) {
      const elapsed = ctx.currentTime - abBuffersRef.current.startedAt;
      offset = (abBuffersRef.current.offset + elapsed) % Math.max(0.05, buf.duration);
    }
    stopAbPlayback();

    const startAt = ctx.currentTime + 0.015;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const vGain = ctx.createGain();
    const lufsCompDb = abLufsMatched && realSide === "b" ? (abBuffersRef.current.matchGainBDb ?? 0) : 0;
    vGain.gain.setValueAtTime(Math.pow(10, (remixVocalGainDb + lufsCompDb) / 20), startAt);
    src.connect(vGain);
    vGain.connect(ctx.destination);

    if (needsBacking && abBuffersRef.current.backing) {
      const bSrc = ctx.createBufferSource();
      bSrc.buffer = abBuffersRef.current.backing;
      const bGain = ctx.createGain();
      bGain.gain.setValueAtTime(Math.pow(10, remixBackingGainDb / 20), startAt);
      bSrc.connect(bGain);
      bGain.connect(ctx.destination);
      abBackingSourceRef.current = bSrc;
      bSrc.start(startAt, Math.min(offset, Math.max(0, abBuffersRef.current.backing.duration - 0.02)));
    }

    src.onended = () => {
      if (abSourceRef.current === src) {
        try {
          abBackingSourceRef.current?.stop();
        } catch {
          // already stopped
        }
        abSourceRef.current = null;
        abBackingSourceRef.current = null;
        setAbPlaying(null);
      }
    };
    abBuffersRef.current.startedAt = startAt;
    abBuffersRef.current.offset = offset;
    abSourceRef.current = src;
    setAbPlaying(side);
    src.start(startAt, offset);
  };

  const pickMode1Backing = async () => {
    const picked = await open({
      multiple: false,
      filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "m4a", "ogg", "aac"] }],
    });
    if (typeof picked === "string" && picked.trim()) {
      setMode1BackingPath(picked);
      abBuffersRef.current.backing = null;
      abBuffersRef.current.backingKey = "";
    }
  };

  const runMode1BackingRemix = async () => {
    const activeVocal = (patchedOutPath || vocalPath).trim();
    if (!activeVocal || !mode1BackingPath.trim()) {
      onToast("请先选择精修干声与原曲伴奏轨后再导出重混母带", true);
      return;
    }
    const ext = masterFormat === "flac24" ? "flac" : "wav";
    const filterName = masterFormat === "flac24" ? "24-bit FLAC Lossless" : "Studio WAV";
    const picked = await save({
      defaultPath: `veora_mode1_remix_${masterPreset}.${ext}`,
      filters: [{ name: filterName, extensions: [ext] }],
    });
    if (!picked) return;
    setRemixBusy(true);
    try {
      const res = await invoke<VocalBackingRemixResult>("remix_vocal_with_backing", {
        request: {
          vocal_path: activeVocal,
          backing_path: mode1BackingPath.trim(),
          output_path: picked,
          vocal_gain_db: remixVocalGainDb,
          backing_gain_db: remixBackingGainDb,
          reverb_wet: remixReverbWet,
          harmony_mode: remixHarmonyMode,
          harmony_gain_db: remixHarmonyGainDb,
          harmony_width: 0.65,
          breath_control: remixBreathControl,
          comp_amount: remixCompAmount,
          presence_db: remixPresenceDb,
          plosive_guard: remixPlosiveGuard,
          deesser_amount: remixDeesserAmount,
          format: masterFormat,
          preset: masterPreset,
          target_lufs_override: null,
          true_peak_ceiling_override: null,
          target_sample_rate: null,
          reference_match_path: remixRefTonePath.trim() ? remixRefTonePath.trim() : null,
          reference_match_strength: remixRefToneStrength,
          timing_reference_vocal_path: remixAlignRefVocalPath.trim() ? remixAlignRefVocalPath.trim() : null,
          timing_max_shift_ms: 40.0,
          stereo_doubler: remixStereoDoubler,
          delay_throw: remixDelayThrow,
          delay_time_ms: remixDelayMs,
          delay_feedback: 0.35,
          delay_sync_mode: remixDelaySyncMode,
          mid_side_pocket: remixMidSidePocket,
          pocket_depth_db: remixPocketDepthDb,
          vocal_rider: remixVocalRider,
          vocal_warmth: remixVocalWarmth,
          vocal_deharsh: remixVocalDeharsh,
          vocal_tuner: remixVocalTuner,
          consonant_protection_spans: ctcConsonantMask,
          vocal_formant_shift: remixVocalFormant,
          mix_profile: remixMixProfile,
          lock_key_to_backing: remixLockBackingKey,
        },
      });
      setRemixResult(res);
      onToast(
        `带伴奏母带重混完成 (${res.format.toUpperCase()} · ${fmtBytes(res.file_size_bytes)})：${res.qc.after_lufs.toFixed(1)} LUFS / ${res.qc.after_true_peak_dbtp.toFixed(2)} dBTP`,
        !res.qc.compliant
      );
    } catch (e) {
      onToast(`带伴奏重混母带失败: ${e}`, true);
    } finally {
      setRemixBusy(false);
    }
  };

  const hasActivePitchBrush = pitchBrush.some((v) => Math.abs(v) > 0.05);

  const resetPitchBrush = useCallback(() => {
    setPitchBrush(Array(PITCH_BRUSH_POINTS).fill(0));
  }, []);

  const paintPitchBrushAt = useCallback(
    (clientX: number, clientY: number, rect: DOMRect) => {
      if (!qcReport || !vocalPitchOverlay || vocalPitchOverlay.midi_bins.length === 0) return;
      const dur = Math.max(0.01, qcReport.duration_sec);
      const winStart = patchReq.start_sec;
      const winEnd = patchReq.end_sec;
      if (winEnd <= winStart + 0.02) return;

      const xRatio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
      const tSec = xRatio * dur;
      if (tSec < winStart - 0.05 || tSec > winEnd + 0.05) return;

      const u = Math.min(1, Math.max(0, (tSec - winStart) / (winEnd - winStart)));
      const brushIdx = Math.min(
        PITCH_BRUSH_POINTS - 1,
        Math.max(0, Math.round(u * (PITCH_BRUSH_POINTS - 1)))
      );

      const cssH = Math.max(40, rect.height || 96);
      const padY = 8;
      const plotH = Math.max(16, cssH - padY * 2);
      const yLocal = Math.min(cssH - padY, Math.max(padY, clientY - rect.top));
      const yNorm = 1 - (yLocal - padY) / plotH;
      const span = Math.max(12, vocalPitchOverlay.max_midi - vocalPitchOverlay.min_midi);
      const targetMidi = vocalPitchOverlay.min_midi + yNorm * span;

      const bins = vocalPitchOverlay.midi_bins;
      const binIdx = Math.min(bins.length - 1, Math.max(0, Math.floor(xRatio * bins.length)));
      let origMidi = bins[binIdx];
      if (!Number.isFinite(origMidi) || origMidi <= 0) {
        // Fall back to median voiced MIDI inside the active phrase window
        const voiced: number[] = [];
        const b0 = Math.max(0, Math.floor((winStart / dur) * bins.length));
        const b1 = Math.min(bins.length, Math.ceil((winEnd / dur) * bins.length));
        for (let b = b0; b < b1; b++) {
          if (bins[b] > 0) voiced.push(bins[b]);
        }
        if (voiced.length === 0) return;
        voiced.sort((a, b) => a - b);
        origMidi = voiced[Math.floor(voiced.length / 2)];
      }

      const rawDelta = targetMidi - origMidi - patchReq.pitch_shift_semitones;
      const clamped = Math.round(Math.min(12, Math.max(-12, rawDelta)) * 4) / 4;

      setPitchBrush((prev) => {
        const next = [...prev];
        next[brushIdx] = clamped;
        if (brushIdx > 0) next[brushIdx - 1] = Number(((next[brushIdx - 1] + clamped) * 0.5).toFixed(2));
        if (brushIdx + 1 < next.length) {
          next[brushIdx + 1] = Number(((next[brushIdx + 1] + clamped) * 0.5).toFixed(2));
        }
        return next;
      });
    },
    [qcReport, vocalPitchOverlay, patchReq.start_sec, patchReq.end_sec, patchReq.pitch_shift_semitones]
  );

  const autoFixOctaveJumpsInWindow = useCallback(() => {
    if (!qcReport || !vocalPitchOverlay || vocalPitchOverlay.midi_bins.length === 0) {
      onToast("请先载入人声轨并生成 F0 音高曲线", true);
      return;
    }
    const dur = Math.max(0.01, qcReport.duration_sec);
    const winStart = patchReq.start_sec;
    const winEnd = patchReq.end_sec;
    if (winEnd <= winStart + 0.02) return;

    const bins = vocalPitchOverlay.midi_bins;
    const b0 = Math.max(0, Math.floor((winStart / dur) * bins.length));
    const b1 = Math.min(bins.length, Math.ceil((winEnd / dur) * bins.length));
    const voiced: number[] = [];
    for (let b = b0; b < b1; b++) {
      if (bins[b] > 0) voiced.push(bins[b]);
    }
    if (voiced.length === 0) {
      onToast("当前精修窗口内未检测到有效浊音 F0", true);
      return;
    }
    voiced.sort((a, b) => a - b);
    const med = voiced[Math.floor(voiced.length / 2)];

    let fixedPts = 0;
    const next = Array.from({ length: PITCH_BRUSH_POINTS }, (_, i) => {
      const u = i / (PITCH_BRUSH_POINTS - 1);
      const tSec = winStart + u * (winEnd - winStart);
      const bi = Math.min(bins.length - 1, Math.max(0, Math.floor((tSec / dur) * bins.length)));
      const m = bins[bi];
      if (m <= 0) return 0;
      const diff = m - med;
      if (diff >= 9.5) {
        fixedPts += 1;
        return -12;
      }
      if (diff <= -9.5) {
        fixedPts += 1;
        return 12;
      }
      return 0;
    });
    setPitchBrush(next);
    setWaveTool("brush");
    onToast(
      fixedPts > 0
        ? `已在窗口内自动标记 ${fixedPts} 处八度跳变拉回（中位音高 ${midiToNoteLabel(med)}）`
        : `当前窗口内未检出 >= 9.5 半音的八度跳变（中位音高 ${midiToNoteLabel(med)}）`
    );
  }, [qcReport, vocalPitchOverlay, patchReq.start_sec, patchReq.end_sec, onToast]);

  const selectDefect = (d: VocalDefect) => {
    setSelectedDefectId(d.id);
    resetPitchBrush();
    setPatchReq((prev) => ({
      ...prev,
      start_sec: Number(Math.max(0, d.start_sec - 0.04).toFixed(3)),
      end_sec: Number((d.end_sec + 0.04).toFixed(3)),
      pitch_shift_semitones: d.suggested_patch.pitch_shift_semitones,
      deess_amount: d.suggested_patch.deess_amount,
      declip_strength: d.suggested_patch.declip_strength,
      gain_db: d.suggested_patch.gain_db,
      protect: d.suggested_patch.protect_hint,
    }));
  };

  const runInspectQc = async (targetPath?: string) => {
    const p = targetPath ?? vocalPath;
    if (!p.trim()) return;
    setQcBusy(true);
    setPatchResult(null);
    try {
      const [report, peaks, pitchOverlay] = await Promise.all([
        invoke<VocalQualityReport>("inspect_vocal_qc", { audioPath: p }),
        invoke<WaveformPeaks>("get_audio_waveform_peaks", { audioPath: p, numBins: 480 }).catch(() => null),
        invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", { audioPath: p, numBins: 480 }).catch(() => null),
      ]);
      setQcReport(report);
      setVocalPeaks(peaks);
      setVocalPitchOverlay(pitchOverlay);
      setBatchPatchResult(null);
      setPatchHistory([{ path: p, label: "原始干声", report }]);
      setHistoryIdx(0);
      stopAbPlayback();
      abBuffersRef.current = { a: null, b: null, startedAt: 0, offset: 0 };
      setAbLufsInfo(null);
      if (report.defects.length > 0) {
        selectDefect(report.defects[0]);
      } else {
        setSelectedDefectId(null);
      }
      onToast(
        `破音巡检完成：健康度 ${report.health_score.toFixed(1)}/100 · 检出 ${report.defects.length} 处异常`
      );
    } catch (e) {
      onToast(`巡检失败: ${e}`, true);
    } finally {
      setQcBusy(false);
    }
  };

  const pickVocalForQc = async () => {
    const picked = await open({
      multiple: false,
      filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a", "aac"] }],
    });
    if (typeof picked === "string") {
      setVocalPath(picked);
      await runInspectQc(picked);
    }
  };

  const runQuickSurgicalPatch = async () => {
    const activeSource =
      historyIdx >= 0 && patchHistory[historyIdx] ? patchHistory[historyIdx].path : vocalPath;
    if (!activeSource.trim()) {
      onToast("请先选择需要精修的人声文件", true);
      return;
    }

    setPatchBusy(true);
    try {
      const payload: SurgicalPatchRequest = {
        ...patchReq,
        pitch_brush_semitones: hasActivePitchBrush ? pitchBrush : [],
      };
      const outcome = await invoke<QuickPatchOutcome>("quick_patch_vocal_window", {
        audioPath: activeSource,
        request: payload,
        voiceCapsulePath: capsulePath.trim() ? capsulePath.trim() : null,
      });
      const res = outcome.result;
      const outPath = outcome.output_path;
      setPatchResult(res);
      setBatchPatchResult(null);
      setPatchedOutPath(outPath);
      setQcReport(res.after);
      resetPitchBrush();
      setPatchHistory((prev) => {
        const base = historyIdx >= 0 ? prev.slice(0, historyIdx + 1) : prev;
        return [
          ...base,
          {
            path: outPath,
            label: `${hasActivePitchBrush ? "画笔" : "单句"} ${res.patched_start_sec.toFixed(1)}-${res.patched_end_sec.toFixed(1)}s`,
            report: res.after,
          },
        ];
      });
      setHistoryIdx((idx) => (idx >= 0 ? idx + 1 : 0));
      stopAbPlayback();
      abBuffersRef.current = { a: null, b: null, startedAt: 0, offset: 0 };
      setAbLufsInfo(null);
      setAbRevealed(false);
      Promise.all([
        invoke<WaveformPeaks>("get_audio_waveform_peaks", { audioPath: outPath, numBins: 480 }).catch(() => null),
        invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", { audioPath: outPath, numBins: 480 }).catch(() => null),
      ]).then(([pk, po]) => {
        if (pk) setVocalPeaks(pk);
        if (po) setVocalPitchOverlay(po);
      });
      onToast(
        `单句快速精修完成 (${res.backend_used})：健康度 ${res.before.health_score.toFixed(1)} → ${res.after.health_score.toFixed(1)}，可直接 A/B 盲听`
      );
    } catch (e) {
      onToast(`单句快速精修失败: ${e}`, true);
    } finally {
      setPatchBusy(false);
    }
  };

  const runSurgicalPatch = async () => {
    const activeSource =
      historyIdx >= 0 && patchHistory[historyIdx] ? patchHistory[historyIdx].path : vocalPath;
    if (!activeSource.trim()) {
      onToast("请先选择需要精修的人声文件", true);
      return;
    }
    const outPath = await save({
      defaultPath: "vocal_patched.wav",
      filters: [{ name: "WAV 24-bit", extensions: ["wav"] }],
    });
    if (!outPath) return;

    setPatchBusy(true);
    try {
      const payload: SurgicalPatchRequest = {
        ...patchReq,
        pitch_brush_semitones: hasActivePitchBrush ? pitchBrush : [],
      };
      const res = await invoke<SurgicalPatchResult>("patch_vocal_window", {
        audioPath: activeSource,
        outputPath: outPath,
        request: payload,
        voiceCapsulePath: capsulePath.trim() ? capsulePath.trim() : null,
      });
      setPatchResult(res);
      setBatchPatchResult(null);
      setPatchedOutPath(outPath);
      setQcReport(res.after);
      resetPitchBrush();
      setPatchHistory((prev) => {
        const base = historyIdx >= 0 ? prev.slice(0, historyIdx + 1) : prev;
        return [
          ...base,
          {
            path: outPath,
            label: `单段 ${res.patched_start_sec.toFixed(1)}-${res.patched_end_sec.toFixed(1)}s`,
            report: res.after,
          },
        ];
      });
      setHistoryIdx((idx) => (idx >= 0 ? idx + 1 : 0));
      stopAbPlayback();
      abBuffersRef.current = { a: null, b: null, startedAt: 0, offset: 0 };
      setAbLufsInfo(null);
      setAbRevealed(false);
      Promise.all([
        invoke<WaveformPeaks>("get_audio_waveform_peaks", { audioPath: outPath, numBins: 480 }).catch(() => null),
        invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", { audioPath: outPath, numBins: 480 }).catch(() => null),
      ]).then(([pk, po]) => {
        if (pk) setVocalPeaks(pk);
        if (po) setVocalPitchOverlay(po);
      });
      onToast(
        `局部精修已导出：健康度 ${res.before.health_score.toFixed(1)} → ${res.after.health_score.toFixed(1)}`
      );
    } catch (e) {
      onToast(`局部精修失败: ${e}`, true);
    } finally {
      setPatchBusy(false);
    }
  };

  const applyHistorySnapshot = (nextIdx: number) => {
    const snap = patchHistory[nextIdx];
    if (!snap) return;
    setHistoryIdx(nextIdx);
    setQcReport(snap.report);
    setPatchedOutPath(nextIdx > 0 ? snap.path : "");
    stopAbPlayback();
    abBuffersRef.current = { a: null, b: null, startedAt: 0, offset: 0 };
      setAbLufsInfo(null);
    setAbRevealed(false);
    invoke<WaveformPeaks>("get_audio_waveform_peaks", { audioPath: snap.path, numBins: 480 })
      .then((pk) => setVocalPeaks(pk))
      .catch(() => {});
    invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", { audioPath: snap.path, numBins: 480 })
      .then((po) => setVocalPitchOverlay(po))
      .catch(() => {});
    onToast(`已切换快照：${snap.label}（健康度 ${snap.report.health_score.toFixed(1)}）`);
  };

  const runBatchAutoPatch = async () => {
    const activeSource =
      historyIdx >= 0 && patchHistory[historyIdx] ? patchHistory[historyIdx].path : vocalPath;
    if (!activeSource.trim()) {
      onToast("请先选择干声文件并完成巡检", true);
      return;
    }
    const outPath = await save({
      defaultPath: activeSource.replace(/\.[^.]+$/, "") + "_batch_patched.wav",
      filters: [{ name: "WAV 24-bit", extensions: ["wav"] }],
    });
    if (!outPath) return;

    setPatchBusy(true);
    try {
      const res = await invoke<BatchAutoPatchResult>("batch_auto_patch_vocal", {
        audioPath: activeSource,
        outputPath: outPath,
        request: {
          min_severity: 0.35,
          max_defects: 8,
          crossfade_ms: patchReq.crossfade_ms,
          resynth_with_voice: patchReq.resynth_with_voice,
          protect: patchReq.protect,
          formant_shift: patchReq.formant_shift,
          neural_model_path: patchReq.neural_model_path ?? null,
          neural_index_path: patchReq.neural_index_path ?? null,
          neural_reference_clip_path: patchReq.neural_reference_clip_path ?? null,
        },
        voiceCapsulePath: capsulePath.trim() ? capsulePath.trim() : null,
      });
      setBatchPatchResult(res);
      setPatchResult(null);
      setPatchedOutPath(outPath);
      setQcReport(res.after);
      setPatchHistory((prev) => {
        const base = historyIdx >= 0 ? prev.slice(0, historyIdx + 1) : prev;
        return [
          ...base,
          {
            path: outPath,
            label: `批量修补 ${res.defects_patched} 处`,
            report: res.after,
          },
        ];
      });
      setHistoryIdx((idx) => (idx >= 0 ? idx + 1 : 0));
      stopAbPlayback();
      abBuffersRef.current = { a: null, b: null, startedAt: 0, offset: 0 };
      setAbLufsInfo(null);
      setAbRevealed(false);
      invoke<WaveformPeaks>("get_audio_waveform_peaks", { audioPath: outPath, numBins: 480 })
        .then((pk) => setVocalPeaks(pk))
        .catch(() => {});
      invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", { audioPath: outPath, numBins: 480 })
        .then((po) => setVocalPitchOverlay(po))
        .catch(() => {});
      onToast(
        `批量精修完成（${res.defects_patched}/${res.defects_targeted} 处）：健康度 ${res.before.health_score.toFixed(1)} → ${res.after.health_score.toFixed(1)}`
      );
    } catch (e) {
      onToast(`批量精修失败: ${e}`, true);
    } finally {
      setPatchBusy(false);
    }
  };

  const pickCurateFiles = async (directory: boolean) => {
    const picked = await open({
      directory,
      multiple: !directory,
      filters: directory
        ? undefined
        : [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a", "aac"] }],
    });
    if (!picked) return;
    const list = Array.isArray(picked) ? picked : [picked];
    setCurateInputs((prev) => Array.from(new Set([...prev, ...list])));
  };

  const runCurateWithConfig = async (activeCfg: CurationConfig) => {
    if (curateInputs.length === 0 || !curateOutDir.trim()) {
      onToast("请先添加原始音源并选择输出目录", true);
      return;
    }
    stopSlicePlayback();
    setMarkedExcludePaths([]);
    setCurateBusy(true);
    try {
      const res = await invoke<DatasetCurationOutcome>("curate_voice_dataset", {
        inputPaths: curateInputs,
        outputDir: curateOutDir,
        voiceName: curateVoiceName.trim() || "VoiceStar",
        config: activeCfg,
        forgeVvoice,
        autoBwe: curateAutoBwe,
      });
      setCurateOutcome(res);
      const gateTag = res.readiness ? ` · 炼丹就绪度 ${res.readiness.score}/100` : "";
      onToast(
        `声纹提纯完成：保留 ${res.curation.accepted_slices}/${res.curation.candidate_slices} 段 (${res.curation.accepted_duration_sec.toFixed(1)}s)${gateTag}`
      );
    } catch (e) {
      onToast(`提纯失败: ${e}`, true);
    } finally {
      setCurateBusy(false);
    }
  };

  const runCurate = () => runCurateWithConfig(curateCfg);

  const toggleSliceAudition = async (slicePath: string) => {
    if (playingSlicePath === slicePath) {
      stopSlicePlayback();
      return;
    }
    stopSlicePlayback();
    stopAbPlayback();
    stopStemPlayback();
    setLoadingSlicePath(slicePath);
    try {
      const b64 = await invoke<string>("read_audio_window_wav_b64", {
        audioPath: slicePath,
        startSec: 0,
        endSec: 20,
        padSec: 0,
      });
      if (!audioCtxRef.current) {
        audioCtxRef.current = new AudioContext();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      const buf = await decodeB64Wav(ctx, b64);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.onended = () => {
        if (sliceSourceRef.current === src) {
          sliceSourceRef.current = null;
          setPlayingSlicePath(null);
        }
      };
      sliceSourceRef.current = src;
      src.start();
      setPlayingSlicePath(slicePath);
    } catch (e) {
      onToast(`试听切片失败: ${e}`, true);
    } finally {
      setLoadingSlicePath(null);
    }
  };

  const toggleMarkExclude = (slicePath: string) => {
    setMarkedExcludePaths((prev) =>
      prev.includes(slicePath) ? prev.filter((p) => p !== slicePath) : [...prev, slicePath]
    );
  };

  const applySlicePruning = async () => {
    if (!curateOutcome || markedExcludePaths.length === 0) return;
    if (markedExcludePaths.length >= curateOutcome.exported_slice_paths.length) {
      onToast("至少需保留 1 条干声切片用于训练，无法全部剔除", true);
      return;
    }
    stopSlicePlayback();
    setPruneBusy(true);
    try {
      const updated = await invoke<DatasetCurationOutcome>("prune_curated_slices", {
        manifestPath: curateOutcome.manifest_path,
        excludedSlicePaths: markedExcludePaths,
      });
      setCurateOutcome(updated);
      setMarkedExcludePaths([]);
      onToast(
        `人工剔除完成：当前保留 ${updated.curation.accepted_slices} 段 (${updated.curation.accepted_duration_sec.toFixed(1)}s)，训练集清单已更新`
      );
    } catch (e) {
      onToast(`剔除切片失败: ${e}`, true);
    } finally {
      setPruneBusy(false);
    }
  };

  const isTrainTerminal = (state: NeuralTrainJobStatus["state"]) =>
    state === "completed" || state === "failed" || state === "cancelled";

  const formatEta = (etaSecs: number | null) => {
    if (etaSecs == null || etaSecs < 0) return "--";
    if (etaSecs === 0) return "0s";
    const mins = Math.floor(etaSecs / 60);
    const secs = Math.floor(etaSecs % 60);
    if (mins >= 60) {
      const hrs = Math.floor(mins / 60);
      return `${hrs}h ${mins % 60}m`;
    }
    return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
  };

  const submitRemoteTrain = async () => {
    if (!curateOutcome) return;
    setTrainBusy(true);
    try {
      const status = await invoke<NeuralTrainJobStatus>("submit_neural_train_job", {
        request: {
          voice_name: curateOutcome.voice_name,
          aliases: [],
          dataset_dir: curateOutcome.slices_dir,
          manifest_path: curateOutcome.manifest_path,
          sample_rate: 48000,
          f0_method: "rmvpe",
          total_epochs: trainEpochs,
          batch_size: 8,
          save_every_epoch: Math.max(25, Math.floor(trainEpochs / 4)),
          build_faiss_index: true,
        },
      });
      setTrainJob(status);
      setTrainAutoPoll(true);
      onToast(`已提交远程 GPU 自训任务：${status.job_id} (${status.total_epochs} epochs)`);
    } catch (e) {
      onToast(`提交远程训练失败: ${e}`, true);
    } finally {
      setTrainBusy(false);
    }
  };

  const pollRemoteTrain = async (silent = false, targetJobId?: string) => {
    const jobId = targetJobId ?? trainJob?.job_id;
    if (!jobId) return;
    if (silent && trainPollInFlightRef.current) return;
    trainPollInFlightRef.current = true;
    if (!silent) setTrainBusy(true);
    try {
      const out = await invoke<TrainPollOutcome>("poll_neural_train_job", {
        jobId,
        aliases: [],
        autoRegisterVault: true,
      });
      if (!targetJobId || trainJob?.job_id === jobId) {
        setTrainJob(out.status);
      }
      if (autoOutcome?.train_job?.job_id === jobId) {
        setAutoOutcome((prev) => (prev ? { ...prev, train_job: out.status } : prev));
      }
      if (out.registered_asset) {
        refreshVault();
        onToast(
          `训练完成并已自动入库 CharacterAssetVault：${out.registered_asset.character_name}`
        );
      } else if (!silent) {
        onToast(
          `训练进度：${out.status.state} · Epoch ${out.status.current_epoch}/${out.status.total_epochs}`
        );
      }
    } catch (e) {
      if (!silent) onToast(`查询训练进度失败: ${e}`, true);
    } finally {
      trainPollInFlightRef.current = false;
      if (!silent) setTrainBusy(false);
    }
  };

  const cancelRemoteTrain = async (targetJobId?: string) => {
    const jobId = targetJobId ?? trainJob?.job_id;
    if (!jobId) return;
    setTrainBusy(true);
    try {
      const status = await invoke<NeuralTrainJobStatus>("cancel_neural_train_job", {
        jobId,
      });
      if (!targetJobId || trainJob?.job_id === jobId) {
        setTrainJob(status);
      }
      if (autoOutcome?.train_job?.job_id === jobId) {
        setAutoOutcome((prev) => (prev ? { ...prev, train_job: status } : prev));
      }
      onToast(`已安全中止远程训练任务：${status.job_id}`);
    } catch (e) {
      onToast(`中止训练失败: ${e}`, true);
    } finally {
      setTrainBusy(false);
    }
  };

  useEffect(() => {
    if (!trainAutoPoll || !trainJob || isTrainTerminal(trainJob.state)) return;
    const timer = window.setInterval(() => {
      void pollRemoteTrain(true, trainJob.job_id);
    }, 2500);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trainAutoPoll, trainJob?.job_id, trainJob?.state]);

  const renderTrainTelemetryCard = (
    job: NeuralTrainJobStatus,
    opts: { showAutoPollToggle?: boolean }
  ) => {
    const active = !isTrainTerminal(job.state);
    const history = job.loss_history ?? [];
    const buildSeriesPath = (selector: (p: NonNullable<NeuralTrainJobStatus["loss_history"]>[number]) => number | null | undefined) => {
      const pts: Array<{ idx: number; val: number }> = [];
      history.forEach((p, idx) => {
        const v = selector(p);
        if (typeof v === "number" && Number.isFinite(v)) {
          pts.push({ idx, val: v });
        }
      });
      if (pts.length < 2) return null;
      const minV = Math.min(...pts.map((p) => p.val));
      const maxV = Math.max(...pts.map((p) => p.val));
      const spanV = Math.max(1e-4, maxV - minV);
      const maxIdx = Math.max(1, history.length - 1);
      return pts
        .map((p, i) => {
          const x = 4 + (p.idx / maxIdx) * 232;
          const y = 50 - ((p.val - minV) / spanV) * 42;
          return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
    };
    const pathG = buildSeriesPath((p) => p.loss_g);
    const pathD = buildSeriesPath((p) => p.loss_d);
    const pathMel = buildSeriesPath((p) => p.mel_loss);

    return (
      <div
        style={{
          fontSize: 11,
          display: "flex",
          flexDirection: "column",
          gap: 6,
          padding: "7px 9px",
          borderRadius: 6,
          border: "1px solid var(--border-subtle)",
          background: "rgba(8, 14, 20, 0.55)",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span className="mono">
            {job.job_id} · <strong>{job.state}</strong> · {job.current_epoch}/{job.total_epochs} (
            {(job.progress * 100).toFixed(0)}%)
            {active ? ` · ETA ${formatEta(job.eta_secs)}` : ""}
          </span>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            {opts.showAutoPollToggle && active && (
              <label style={{ display: "inline-flex", alignItems: "center", gap: 3, fontSize: 10.5 }}>
                <input
                  type="checkbox"
                  checked={trainAutoPoll}
                  onChange={(e) => setTrainAutoPoll(e.target.checked)}
                />
                自动轮询
              </label>
            )}
            <button
              onClick={() => pollRemoteTrain(false, job.job_id)}
              disabled={trainBusy}
              style={{ fontSize: 10.5, padding: "2px 8px" }}
            >
              刷新进度
            </button>
            {active && (
              <button
                onClick={() => cancelRemoteTrain(job.job_id)}
                disabled={trainBusy}
                style={{
                  fontSize: 10.5,
                  padding: "2px 8px",
                  borderColor: "rgba(248, 113, 113, 0.55)",
                  color: "#f87171",
                }}
              >
                中止训练
              </button>
            )}
          </div>
        </div>
        <div
          style={{
            width: "100%",
            height: 4,
            borderRadius: 2,
            background: "rgba(255,255,255,0.08)",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              width: `${Math.max(0, Math.min(100, job.progress * 100))}%`,
              height: "100%",
              background:
                job.state === "failed" || job.state === "cancelled"
                  ? "#f87171"
                  : job.state === "completed"
                    ? "#34d399"
                    : "#22d3ee",
              transition: "width 240ms ease",
            }}
          />
        </div>
        <div className="mono" style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 10.5 }}>
          <span style={{ color: "#22d3ee" }}>
            Loss G: {job.loss_g !== null ? job.loss_g.toFixed(2) : "--"}
          </span>
          <span style={{ color: "#fbbf24" }}>
            Loss D: {job.loss_d !== null ? job.loss_d.toFixed(2) : "--"}
          </span>
          <span style={{ color: "#34d399" }}>
            Mel: {job.mel_loss != null ? job.mel_loss.toFixed(2) : "--"}
          </span>
          {history.length > 0 && (
            <span style={{ color: "var(--ink-muted)" }}>采样点: {history.length}</span>
          )}
        </div>
        {(pathG || pathD || pathMel) && (
          <svg
            viewBox="0 0 240 56"
            preserveAspectRatio="none"
            style={{
              width: "100%",
              height: 54,
              borderRadius: 4,
              background: "rgba(4, 9, 14, 0.72)",
              border: "1px solid rgba(255,255,255,0.06)",
            }}
            aria-label="RVC training loss convergence sparkline"
          >
            <line x1="4" y1="28" x2="236" y2="28" stroke="rgba(255,255,255,0.08)" strokeDasharray="3,3" />
            {pathMel && <path d={pathMel} fill="none" stroke="#34d399" strokeWidth="1.4" opacity="0.85" />}
            {pathD && <path d={pathD} fill="none" stroke="#fbbf24" strokeWidth="1.4" opacity="0.9" />}
            {pathG && <path d={pathG} fill="none" stroke="#22d3ee" strokeWidth="1.8" />}
          </svg>
        )}
        <div style={{ color: "var(--ink-secondary)", fontSize: 10.5 }}>
          {job.message}
          {job.model_path ? ` · ${job.model_path}` : ""}
        </div>
      </div>
    );
  };

  const runHunt = async () => {
    if (!huntPrompt.trim()) return;
    setHuntBusy(true);
    try {
      const plan = await invoke<VoiceHuntPlan>("hunt_voice_for_prompt", {
        request: {
          prompt: huntPrompt.trim(),
          character_override: null,
          song_override: null,
          reference_clip_path: huntRefPath.trim() ? huntRefPath.trim() : null,
          allow_online_lookup: allowOnline,
        },
      });
      setHuntPlan(plan);
      onToast(`寻声瀑布流完成：${HUNT_TIER_LABEL[plan.selected_tier]}`);
    } catch (e) {
      onToast(`寻声失败: ${e}`, true);
    } finally {
      setHuntBusy(false);
    }
  };

  const runAutonomousCover = async () => {
    if (!huntPrompt.trim() || !autoSongPath.trim() || !autoOutDir.trim()) {
      onToast("请填写一句话指令、原曲音频和输出目录", true);
      return;
    }
    setAutoBusy(true);
    setMode3Events([]);
    stopStemPlayback();
    setStemWin(null);
    try {
      const outcome = await invoke<AutonomousCoverOutcome>("execute_autonomous_cover_cmd", {
        request: {
          prompt: huntPrompt.trim(),
          song_audio_path: autoSongPath.trim(),
          output_dir: autoOutDir.trim(),
          character_override: null,
          song_override: null,
          reference_clip_path: huntRefPath.trim() ? huntRefPath.trim() : null,
          raw_source_paths: autoRawSources,
          allow_online_lookup: allowOnline,
          allow_public_sourcing: allowPublicSourcing,
          allow_auto_train: allowAutoTrain,
          pre_dereverb: autoPreDereverb,
          train_epochs: 200,
          run_post_qc: true,
          harmony_mode: autoHarmonyMode,
          harmony_gain_db: autoHarmonyGainDb,
          breath_control: autoBreathControl,
          comp_amount: autoCompAmount,
          plosive_guard: autoPlosiveGuard,
          deesser_amount: autoDeesserAmount,
          mix_profile: autoMixProfile,
        },
      });
      setAutoOutcome(outcome);
      setHuntPlan(outcome.plan);
      if (outcome.registered_asset) {
        refreshVault();
      }
      onToast(
        outcome.completed
          ? `全自动翻唱完成（${outcome.backend_used}）`
          : "寻声执行暂挂，请查看阶段提示或补充参考干声/素材",
        !outcome.completed
      );
    } catch (e) {
      onToast(`全自动翻唱失败: ${e}`, true);
    } finally {
      setAutoBusy(false);
    }
  };

  const downloadCommunityCandidate = async (repoId: string) => {
    const charName = huntPlan?.intent.character_query?.trim() || repoId.split("/")[1] || "CommunityVoice";
    setDownloadingRepo(repoId);
    try {
      const out = await invoke<CommunityDownloadOutcome>("download_community_model", {
        request: {
          repo_id: repoId,
          character_name: charName,
          aliases: [],
          max_file_size_mb: 256,
          timeout_secs: 180,
        },
      });
      refreshVault();
      onToast(
        `已下载并入库 L1：${out.registered_asset.character_name} (${(out.model_bytes / 1048576).toFixed(1)} MB · sha256:${out.model_sha256.slice(0, 10)})`
      );
    } catch (e) {
      onToast(`社区音模下载失败: ${e}`, true);
    } finally {
      setDownloadingRepo(null);
    }
  };

  const registerVaultAsset = async () => {
    if (!regName.trim() || !regModelPath.trim()) {
      onToast("请填写角色名并选择模型文件路径", true);
      return;
    }
    try {
      const aliases = regAliases
        .split(/[,，\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      await invoke<CharacterAssetCard>("register_character_asset", {
        input: {
          character_name: regName.trim(),
          aliases,
          model_tier: regTier,
          model_path: regModelPath.trim(),
          index_path: null,
          sample_preview_path: null,
          source_origin: "desktop-manual-register",
        },
      });
      setRegName("");
      setRegAliases("");
      setRegModelPath("");
      refreshVault();
      onToast("角色音模已入库，后续 L1 寻声将自动秒命中");
    } catch (e) {
      onToast(`入库失败: ${e}`, true);
    }
  };

  const runVaultHealthCheck = async () => {
    setVaultHealthBusy(true);
    try {
      const report = await invoke<VaultHealthReport>("inspect_character_vault_health", {
        computeSha256: true,
      });
      setVaultHealth(report);
      onToast(
        report.broken_assets === 0
          ? `资产库巡检全绿：${report.healthy_assets}/${report.total_assets} 个音模路径与 SHA-256 正常`
          : `资产库巡检发现 ${report.broken_assets} 个异常音模，请检查缺失路径`,
        report.broken_assets > 0
      );
    } catch (e) {
      onToast(`资产库巡检失败: ${e}`, true);
    } finally {
      setVaultHealthBusy(false);
    }
  };

  const startEditVaultAsset = (a: CharacterAssetCard) => {
    setEditingAssetId(a.asset_id);
    setEditName(a.character_name);
    setEditAliases(a.aliases.join(", "));
    setEditIndexPath(a.index_path ?? "");
  };

  const saveEditVaultAsset = async (assetId: string) => {
    if (!editName.trim()) {
      onToast("角色名不能为空", true);
      return;
    }
    setVaultActionBusy(true);
    try {
      const aliases = editAliases
        .split(/[,，/]/)
        .map((s) => s.trim())
        .filter(Boolean);
      await invoke<CharacterAssetCard>("update_character_asset", {
        assetId,
        input: {
          character_name: editName.trim(),
          aliases,
          index_path: editIndexPath.trim(),
        },
      });
      setEditingAssetId(null);
      refreshVault();
      onToast("角色资产元数据已更新");
    } catch (e) {
      onToast(`更新角色资产失败: ${e}`, true);
    } finally {
      setVaultActionBusy(false);
    }
  };

  const removeVaultAsset = async (a: CharacterAssetCard) => {
    setVaultActionBusy(true);
    try {
      await invoke<CharacterAssetCard>("remove_character_asset", {
        assetId: a.asset_id,
      });
      if (editingAssetId === a.asset_id) {
        setEditingAssetId(null);
      }
      setVaultHealth((prev) => {
        if (!prev) return null;
        const items = prev.items.filter((i) => i.asset_id !== a.asset_id);
        const healthy_assets = items.filter((i) => i.healthy).length;
        return {
          total_assets: items.length,
          healthy_assets,
          broken_assets: items.length - healthy_assets,
          items,
        };
      });
      refreshVault();
      onToast(`已从资产库移除「${a.character_name}」（本地模型文件未删除）`);
    } catch (e) {
      onToast(`移除角色资产失败: ${e}`, true);
    } finally {
      setVaultActionBusy(false);
    }
  };

  const tagVaultAssetRange = async (a: CharacterAssetCard) => {
    const picked = await open({
      multiple: false,
      filters: [{ name: "Reference Dry Vocal", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
    });
    if (typeof picked !== "string" || !picked.trim()) return;
    setVaultActionBusy(true);
    try {
      const updated = await invoke<CharacterAssetCard>("auto_tag_character_asset_range", {
        assetId: a.asset_id,
        audioPath: picked,
      });
      refreshVault();
      onToast(
        `已为「${updated.character_name}」自动标注音域：${updated.vocal_range?.range_label ?? "完成"}`
      );
    } catch (e) {
      onToast(`音域自动标注失败: ${e}`, true);
    } finally {
      setVaultActionBusy(false);
    }
  };

  const addSongsToBatchQueue = async () => {
    const picked = await open({
      multiple: true,
      filters: [{ name: "Audio Tracks", extensions: ["wav", "flac", "mp3", "ogg", "m4a", "aac"] }],
    });
    const paths = Array.isArray(picked) ? picked : typeof picked === "string" ? [picked] : [];
    if (paths.length === 0) return;
    const charName = batchQueueCharacter.trim() || "弦卷心";
    setBatchQueueItems((prev) => {
      const existing = new Set(prev.map((x) => x.song_audio_path));
      const added: BatchCoverQueueItem[] = [];
      for (const p of paths) {
        if (existing.has(p)) continue;
        const base = (p.split(/[/\\]/).pop() ?? p).replace(/\.[^.]+$/, "");
        added.push({
          prompt: `让${charName}唱《${base}》`,
          song_audio_path: p,
          character_override: charName,
          song_override: base,
        });
      }
      return [...prev, ...added];
    });
  };

  const runBatchCoverQueue = async (skipCompleted = false) => {
    if (batchQueueItems.length === 0) {
      onToast("请先向批量队列添加至少 1 首歌曲", true);
      return;
    }
    let outRoot = batchQueueOutDir.trim();
    if (!outRoot) {
      const picked = await open({ directory: true, multiple: false });
      if (typeof picked !== "string" || !picked.trim()) return;
      outRoot = picked;
      setBatchQueueOutDir(outRoot);
    }
    setBatchQueueBusy(true);
    setBatchQueueCancelling(false);
    setBatchQueueOutcome(null);
    setMode3Events([]);
    try {
      const res = await invoke<BatchCoverQueueOutcome>("execute_batch_cover_queue_cmd", {
        request: {
          items: batchQueueItems,
          output_root_dir: outRoot,
          allow_online_lookup: allowOnline,
          allow_public_sourcing: allowPublicSourcing,
          allow_auto_train: allowAutoTrain,
          pre_dereverb: autoPreDereverb,
          export_preset: batchQueuePreset === "none" ? null : batchQueuePreset,
          export_format: batchQueuePreset === "none" ? null : "flac24",
          skip_completed: skipCompleted,
        },
      });
      setBatchQueueOutcome(res);
      refreshVault();
      const skippedCount = res.skipped_items ?? 0;
      onToast(
        `${res.cancelled ? "批量队列已安全中止" : "批量翻唱队列完成"}：成功 ${res.succeeded_items}/${res.total_items} 首${
          skippedCount > 0 ? `（跳过 ${skippedCount}）` : ""
        } (${(res.total_elapsed_ms / 1000).toFixed(1)}s)`,
        res.failed_items > 0 || res.cancelled
      );
    } catch (e) {
      onToast(`批量队列执行失败: ${e}`, true);
    } finally {
      setBatchQueueBusy(false);
      setBatchQueueCancelling(false);
    }
  };

  const cancelBatchCoverQueue = async () => {
    if (!batchQueueBusy || batchQueueCancelling) return;
    setBatchQueueCancelling(true);
    try {
      const wasRunning = await invoke<boolean>("cancel_batch_cover_queue");
      onToast(
        wasRunning
          ? "已发送安全中止信号，将在当前曲目收尾后停止队列"
          : "当前无运行中的批量队列",
        false
      );
    } catch (e) {
      onToast(`发送中止信号失败: ${e}`, true);
      setBatchQueueCancelling(false);
    }
  };

  const useVaultAssetInMode1 = (a: CharacterAssetCard) => {
    if (a.model_tier === "preview_vvoice") {
      setCapsulePath(a.model_path);
      setPatchReq((prev) => ({
        ...prev,
        resynth_with_voice: true,
        neural_model_path: null,
        neural_index_path: null,
      }));
    } else {
      setPatchReq((prev) => ({
        ...prev,
        resynth_with_voice: true,
        neural_model_path: a.model_path,
        neural_index_path: a.index_path ?? null,
      }));
    }
    setTab("qc_patch");
    onToast(`已将「${a.character_name}」设为 Mode 1 局部重绘目标音色`);
  };

  return (
    <aside className="tm-drawer">
      <div className="tm-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Layers size={15} color="#7dffb0" />
          <strong style={{ fontSize: 13 }}>Veora 三态闭环工作站</strong>
          <span className="tm-badge neon">M1 · M2 · M3</span>
          {sessionSavedAtMs && (
            <span className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
              快照 {new Date(sessionSavedAtMs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
            </span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {sessionSavedAtMs && (
            <button onClick={resetStudioSession} style={{ fontSize: 10.5, padding: "2px 7px" }} title="清空自动持久化的本地工作台快照">
              重置会话
            </button>
          )}
          <button onClick={onClose} aria-label="关闭三态工作站">
            <X size={13} /> 关闭
          </button>
        </div>
      </div>

      <div className="tm-tabs">
        <button className={tab === "qc_patch" ? "active" : ""} onClick={() => setTab("qc_patch")}>
          <Activity size={12} /> 1. 破音巡检与精修
        </button>
        <button className={tab === "curate" ? "active" : ""} onClick={() => setTab("curate")}>
          <Database size={12} /> 2. 喂料声纹提纯
        </button>
        <button className={tab === "hunter" ? "active" : ""} onClick={() => setTab("hunter")}>
          <Search size={12} /> 3. AI 一句话寻声
        </button>
      </div>

      <div
        style={{
          padding: "7px 14px",
          borderBottom: "1px solid var(--border-subtle)",
          background: nodeStatus?.reachable ? "rgba(125,255,176,0.06)" : "rgba(245,158,11,0.06)",
          fontSize: 11,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: "50%",
                flexShrink: 0,
                background: nodeStatus?.reachable ? "#7dffb0" : "#f59e0b",
              }}
            />
            <span style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {nodeStatus?.reachable
                ? `神经节点在线 · ${nodeStatus.health?.device ?? "GPU"} (${nodeStatus.health?.vram_gb.toFixed(0) ?? "?"} GB)`
                : `神经节点离线 · ${
                    nodeStatus?.fallback_policy === "strict_studio"
                      ? "StrictStudio 硬阻断"
                      : "显式预览降级"
                  }`}
            </span>
          </div>
          <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
            <button
              onClick={runNodeDiagnostics}
              disabled={diagBusy}
              style={{ fontSize: 10.5, padding: "2px 8px" }}
            >
              {diagBusy ? "诊断中..." : "一键诊断"}
            </button>
            <button
              onClick={() => {
                setOnnxExpanded((v) => !v);
                setNodeExpanded(false);
              }}
              style={{
                fontSize: 10.5,
                padding: "2px 8px",
                borderColor:
                  onnxStatus?.compiled_in &&
                  onnxStatus.enabled &&
                  onnxStatus.ort_dylib_exists &&
                  (onnxStatus.separator_model_ready || onnxStatus.rmvpe_model_ready)
                    ? "rgba(125,255,176,0.45)"
                    : undefined,
                color:
                  onnxStatus?.compiled_in &&
                  onnxStatus.enabled &&
                  onnxStatus.ort_dylib_exists &&
                  (onnxStatus.separator_model_ready || onnxStatus.rmvpe_model_ready)
                    ? "#7dffb0"
                    : undefined,
              }}
              title={onnxStatus?.warnings[0] ?? "配置纯 Rust 本地 ONNX Runtime（RoFormer / RMVPE）"}
            >
              {onnxExpanded
                ? "收起 ONNX"
                : onnxStatus?.compiled_in &&
                    onnxStatus.enabled &&
                    onnxStatus.ort_dylib_exists &&
                    (onnxStatus.separator_model_ready || onnxStatus.rmvpe_model_ready)
                  ? `本地 ONNX ✓`
                  : "本地 ONNX"}
            </button>
            <button
              onClick={() => {
                setNodeExpanded((v) => !v);
                setOnnxExpanded(false);
              }}
              style={{ fontSize: 10.5, padding: "2px 8px" }}
            >
              {nodeExpanded ? "收起配置" : "节点配置"}
            </button>
          </div>
        </div>

        {nodeExpanded && (
          <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 8 }}>
            <div className="tm-row">
              <input
                type="text"
                placeholder="http://127.0.0.1:18480"
                value={nodeCfg.endpoint_url}
                onChange={(e) => setNodeCfg({ ...nodeCfg, endpoint_url: e.target.value })}
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <select
                value={nodeCfg.fallback_policy}
                onChange={(e) =>
                  setNodeCfg({ ...nodeCfg, fallback_policy: e.target.value as FallbackPolicy })
                }
                style={{ padding: "4px 6px" }}
              >
                <option value="allow_preview_with_warning">允许预览降级并告警</option>
                <option value="strict_studio">StrictStudio 硬阻断</option>
              </select>
              <button className="cta-cyan" onClick={saveAndProbeNode} disabled={nodeBusy}>
                {nodeBusy ? "探测中..." : "保存并探测"}
              </button>
            </div>
            {nodeDiag && (
              <div
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 6,
                  padding: "6px 8px",
                  background: "rgba(8, 13, 18, 0.55)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>
                    端到端能力自检 · {nodeDiag.overall_studio_ready ? "录音棚就绪" : "受限/离线"}
                  </strong>
                  <span className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
                    /health RTT {nodeDiag.health_latency_ms} ms
                  </span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                  {nodeDiag.checks.map((chk) => {
                    const colorMap: Record<DiagnosticState, string> = {
                      pass: "#7dffb0",
                      warn: "#fbbf24",
                      fail: "#f87171",
                      skipped: "var(--ink-muted)",
                    };
                    return (
                      <div
                        key={chk.name}
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          gap: 8,
                          fontSize: 10.5,
                        }}
                      >
                        <span className="mono" style={{ color: colorMap[chk.state] }}>
                          [{chk.state.toUpperCase()}] {chk.name}
                        </span>
                        <span
                          style={{
                            color: "var(--ink-secondary)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                          title={chk.detail}
                        >
                          {chk.detail}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
            {nodeStatus?.warnings && nodeStatus.warnings.length > 0 && (
              <div style={{ color: "#fbbf24", fontSize: 10.5 }}>
                {nodeStatus.warnings[0]}
              </div>
            )}
          </div>
        )}

        {onnxExpanded && (
          <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 8 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={onnxForm.enabled}
                  onChange={(e) => setOnnxForm({ ...onnxForm, enabled: e.target.checked })}
                />
                <span>启用本地 ONNX 离线神经推理（零 Python）</span>
              </label>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <select
                  value={onnxForm.execution_provider}
                  onChange={(e) =>
                    setOnnxForm({
                      ...onnxForm,
                      execution_provider: e.target.value as LocalOnnxExecutionProvider,
                    })
                  }
                  style={{ padding: "3px 6px", fontSize: 10.5 }}
                >
                  <option value="auto">EP: Auto (GPU→CPU)</option>
                  <option value="cuda">EP: CUDA</option>
                  <option value="coreml">EP: CoreML</option>
                  <option value="directml">EP: DirectML</option>
                  <option value="cpu">EP: CPU</option>
                </select>
                <button className="cta-cyan" onClick={saveAndProbeLocalOnnx} disabled={onnxBusy}>
                  {onnxBusy ? "探测中..." : "保存并探测"}
                </button>
              </div>
            </div>

            <div className="tm-row">
              <input
                type="text"
                placeholder="ONNX Runtime 动态库路径 (libonnxruntime.so / .dll / .dylib，留空读 ORT_DYLIB_PATH)"
                value={onnxForm.ort_dylib_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, ort_dylib_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button onClick={() => pickOnnxPath("ort_dylib_path")} style={{ fontSize: 10.5, padding: "3px 7px" }}>
                选择库
              </button>
            </div>

            <div className="tm-row">
              <input
                type="text"
                placeholder="Mel-Band / BS-RoFormer 人声分离权重 (.onnx)"
                value={onnxForm.separator_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, separator_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("separator_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选分离模型
              </button>
            </div>

            <div className="tm-row">
              <input
                type="text"
                placeholder="RMVPE 高精度音高提取权重 (.onnx)"
                value={onnxForm.rmvpe_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, rmvpe_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("rmvpe_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选 RMVPE
              </button>
            </div>

            <div className="tm-row">
              <input
                type="text"
                placeholder="ContentVec / HuBERT 768-D 声学特征权重 (.onnx)"
                value={onnxForm.contentvec_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, contentvec_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("contentvec_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选 ContentVec
              </button>
            </div>

            <div className="tm-row">
              <input
                type="text"
                placeholder="默认 RVC v2 本地音模权重 (.onnx，48kHz)"
                value={onnxForm.rvc_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, rvc_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("rvc_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选 RVC v2
              </button>
            </div>

            <div className="tm-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <input
                type="text"
                placeholder="可选 RVC 特征索引 (.veora_index / .npy)"
                value={onnxForm.rvc_index_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, rvc_index_path: e.target.value || null })
                }
                style={{ flex: 1, minWidth: 160, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("rvc_index_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选索引
              </button>
              <label
                className="mono"
                style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 10 }}
              >
                <span>index_rate {(onnxForm.rvc_index_rate ?? 0.5).toFixed(2)}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={onnxForm.rvc_index_rate ?? 0.5}
                  onChange={(e) =>
                    setOnnxForm({ ...onnxForm, rvc_index_rate: parseFloat(e.target.value) })
                  }
                  style={{ width: 68 }}
                />
              </label>
            </div>

            <div className="tm-row" style={{ gap: 6 }}>
              <input
                type="text"
                placeholder="可选 BWE 神经带宽扩展权重 (Apollo / FlashSR .onnx，修复 16kHz 截断高频)"
                value={onnxForm.bwe_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, bwe_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("bwe_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选 BWE 模型
              </button>
            </div>

            <div className="tm-row" style={{ gap: 6 }}>
              <input
                type="text"
                placeholder="可选 CTC 歌词强迫对齐权重 (Wav2Vec2 / HuBERT .onnx，纯文本自动打轴)"
                value={onnxForm.ctc_align_model_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, ctc_align_model_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("ctc_align_model_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选 CTC 模型
              </button>
            </div>

            <div className="tm-row" style={{ gap: 6 }}>
              <input
                type="text"
                placeholder="配套 CTC 词表 (vocab.json / vocab.txt)"
                value={onnxForm.ctc_vocab_path ?? ""}
                onChange={(e) =>
                  setOnnxForm({ ...onnxForm, ctc_vocab_path: e.target.value || null })
                }
                style={{ flex: 1, padding: "4px 6px" }}
              />
              <button
                onClick={() => pickOnnxPath("ctc_vocab_path")}
                style={{ fontSize: 10.5, padding: "3px 7px" }}
              >
                选词表
              </button>
            </div>

            <div className="tm-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <label
                className="mono"
                style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 10.5 }}
              >
                <span>会话缓存池上限</span>
                <select
                  value={onnxForm.session_pool_max_mb ?? 2048}
                  onChange={(e) =>
                    setOnnxForm({
                      ...onnxForm,
                      session_pool_max_mb: parseInt(e.target.value, 10),
                    })
                  }
                  style={{ padding: "2px 6px", fontSize: 10.5 }}
                >
                  <option value={0}>关闭 (0 MB)</option>
                  <option value={512}>512 MB</option>
                  <option value={1024}>1024 MB</option>
                  <option value={2048}>2048 MB (默认)</option>
                  <option value={4096}>4096 MB</option>
                  <option value={8192}>8192 MB</option>
                </select>
              </label>
              <label
                style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 10.5, cursor: "pointer" }}
                title="GPU/CoreML/DirectML 优先启用 FP16 推理以降低显存与延迟"
              >
                <input
                  type="checkbox"
                  checked={onnxForm.prefer_fp16 ?? true}
                  onChange={(e) => setOnnxForm({ ...onnxForm, prefer_fp16: e.target.checked })}
                />
                <span>FP16 量化优先</span>
              </label>
              <button
                onClick={clearOnnxSessionPool}
                disabled={onnxBusy}
                style={{ fontSize: 10.5, padding: "2px 8px", marginLeft: "auto" }}
                title="立即释放常驻内存/显存中的 ONNX 推理会话"
              >
                释放缓存池
              </button>
            </div>

            {onnxStatus && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, fontSize: 10 }}>
                <span
                  className="mono"
                  style={{ color: onnxStatus.compiled_in ? "#7dffb0" : "#fbbf24" }}
                >
                  [{onnxStatus.compiled_in ? "COMPILED" : "FEATURE OFF"}] local-onnx
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.ort_dylib_exists ? "#7dffb0" : "#f87171" }}
                >
                  [{onnxStatus.ort_dylib_exists ? "OK" : "MISSING"}] ORT dylib
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.separator_model_ready ? "#7dffb0" : "var(--ink-secondary)" }}
                >
                  [{onnxStatus.separator_model_ready ? "READY" : "NONE"}] RoFormer
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.rmvpe_model_ready ? "#7dffb0" : "var(--ink-secondary)" }}
                >
                  [{onnxStatus.rmvpe_model_ready ? "READY" : "NONE"}] RMVPE
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.contentvec_model_ready ? "#7dffb0" : "var(--ink-secondary)" }}
                >
                  [{onnxStatus.contentvec_model_ready ? "READY" : "NONE"}] ContentVec
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.rvc_model_ready ? "#7dffb0" : "var(--ink-secondary)" }}
                >
                  [{onnxStatus.rvc_model_ready ? "READY" : "NONE"}] RVC v2
                </span>
                <span
                  className="mono"
                  style={{ color: onnxStatus.rvc_index_ready ? "#38bdf8" : "var(--ink-secondary)" }}
                >
                  [{onnxStatus.rvc_index_ready ? "READY" : "NONE"}] Index (
                  {(onnxStatus.rvc_index_rate ?? 0.5).toFixed(2)})
                </span>
                {onnxStatus.session_pool && (
                  <span
                    className="mono"
                    style={{
                      color:
                        onnxStatus.session_pool.resident_sessions > 0
                          ? "#7dffb0"
                          : "var(--ink-secondary)",
                    }}
                  >
                    [POOL {onnxStatus.session_pool.resident_sessions}s ·{" "}
                    {(onnxStatus.session_pool.resident_bytes / (1024 * 1024)).toFixed(0)}/
                    {onnxStatus.session_pool_max_mb ?? 2048}MB · H:{onnxStatus.session_pool.hits}/M:
                    {onnxStatus.session_pool.misses}]
                  </span>
                )}
                <span
                  className="mono"
                  style={{
                    color: onnxStatus.prefer_fp16 ? "#a78bfa" : "var(--ink-secondary)",
                  }}
                >
                  [{onnxStatus.prefer_fp16 ? "FP16" : "FP32"}]
                </span>
              </div>
            )}

            {onnxStatus?.warnings && onnxStatus.warnings.length > 0 && (
              <div style={{ color: "#fbbf24", fontSize: 10.5 }}>
                {onnxStatus.warnings.join(" · ")}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="tm-body">
        {tab === "qc_patch" && (
          <>
            <div className="tm-card" style={{ padding: "8px 10px" }}>
              <div className="lab-section-title" style={{ marginBottom: liveVcExpanded ? 6 : 0 }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  {liveVcActive ? <Mic size={12} color="#7dffb0" /> : <MicOff size={12} />}
                  麦克风实时选音色试音 (Live VC Preview · 环形缓冲 + VAD 门控)
                </span>
                <div style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
                  {liveVcActive && liveVcTelemetry && (
                    <span
                      className="mono"
                      style={{
                        fontSize: 10,
                        color: liveVcTelemetry.vad_active ? "#7dffb0" : "var(--ink-secondary)",
                      }}
                    >
                      {liveVcTelemetry.vad_active ? "VOICED" : "VAD SILENCE"} ·{" "}
                      {liveVcTelemetry.latency_ms}ms · {liveVcTelemetry.rtf.toFixed(2)}x
                    </span>
                  )}
                  <button
                    onClick={() => setLiveVcExpanded((v) => !v)}
                    style={{ fontSize: 10.5, padding: "2px 8px" }}
                  >
                    {liveVcExpanded ? "收起试音" : "展开试音"}
                  </button>
                </div>
              </div>

              {liveVcExpanded && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div className="tm-row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    <select
                      value={liveVcVoiceId}
                      onChange={(e) => setLiveVcVoiceId(e.target.value)}
                      disabled={liveVcActive}
                      style={{ flex: 1, minWidth: 140, padding: "3px 6px", fontSize: 10.5 }}
                    >
                      <option value="">默认本地 ONNX RVC v2 模型</option>
                      {vaultAssets.map((a) => (
                        <option key={a.asset_id} value={a.asset_id}>
                          {a.character_name} ({a.model_tier})
                        </option>
                      ))}
                    </select>
                    <select
                      value={liveVcBlockMs}
                      onChange={(e) => setLiveVcBlockMs(parseInt(e.target.value, 10))}
                      disabled={liveVcActive}
                      style={{ padding: "3px 6px", fontSize: 10.5 }}
                    >
                      <option value={250}>块长 250ms</option>
                      <option value={320}>块长 320ms</option>
                      <option value={500}>块长 500ms</option>
                    </select>
                    <button
                      className={liveVcActive ? "" : "cta-cyan"}
                      onClick={startLiveVcPreview}
                      style={{
                        fontSize: 10.5,
                        padding: "3px 10px",
                        borderColor: liveVcActive ? "#ef5b5b" : undefined,
                        color: liveVcActive ? "#ff9c9c" : undefined,
                      }}
                    >
                      {liveVcActive ? "停止试音" : "开始麦克风试音"}
                    </button>
                  </div>

                  <div className="tm-row" style={{ gap: 10, flexWrap: "wrap", fontSize: 10.5 }}>
                    <label className="mono" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span>VAD 门限 {liveVcVadDb} dB</span>
                      <input
                        type="range"
                        min={-60}
                        max={-20}
                        step={1}
                        value={liveVcVadDb}
                        disabled={liveVcActive}
                        onChange={(e) => setLiveVcVadDb(parseInt(e.target.value, 10))}
                        style={{ width: 74 }}
                      />
                    </label>
                    <label className="mono" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span>移调 {liveVcSemitone >= 0 ? `+${liveVcSemitone}` : liveVcSemitone} st</span>
                      <input
                        type="range"
                        min={-12}
                        max={12}
                        step={1}
                        value={liveVcSemitone}
                        disabled={liveVcActive}
                        onChange={(e) => setLiveVcSemitone(parseInt(e.target.value, 10))}
                        style={{ width: 74 }}
                      />
                    </label>
                    {liveVcTelemetry && (
                      <span
                        className="mono"
                        style={{
                          marginLeft: "auto",
                          color: liveVcTelemetry.is_studio_neural ? "#7dffb0" : "#fbbf24",
                        }}
                      >
                        [{liveVcTelemetry.backend_used}]
                      </span>
                    )}
                  </div>

                  {liveVcTelemetry?.warnings && liveVcTelemetry.warnings.length > 0 && (
                    <div style={{ color: "#fbbf24", fontSize: 10.5 }}>
                      {liveVcTelemetry.warnings[0]}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="tm-card">
              <div className="lab-section-title">
                <span>Mode 1 · 干声破音巡检与标红定位</span>
                <span className="mono">{qcReport ? `${qcReport.duration_sec.toFixed(1)}s` : "待载入"}</span>
              </div>
              <div className="tm-row">
                <button className="cta-cyan" onClick={pickVocalForQc} disabled={qcBusy}>
                  <FolderOpen size={12} /> {qcBusy ? "巡检中..." : "选择人声轨并巡检"}
                </button>
                {vocalPath && (
                  <button onClick={() => runInspectQc()} disabled={qcBusy}>
                    重新巡检
                  </button>
                )}
              </div>
              {vocalPath && (
                <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)", wordBreak: "break-all" }}>
                  {vocalPath}
                </div>
              )}

              {qcReport && (
                <>
                  <div className="meter-grid">
                    <div className="meter-box">
                      <div className="lbl">人声健康度</div>
                      <div className="val mono" style={{ color: qcReport.health_score >= 90 ? "#7dffb0" : "#ff9c9c" }}>
                        {qcReport.health_score.toFixed(1)}
                      </div>
                    </div>
                    <div className="meter-box">
                      <div className="lbl">峰值电平</div>
                      <div className="val mono">{qcReport.peak_dbfs.toFixed(2)} dB</div>
                    </div>
                    <div className="meter-box">
                      <div className="lbl">检出缺陷</div>
                      <div className="val mono" style={{ color: qcReport.defects.length > 0 ? "#ef5b5b" : "#7dffb0" }}>
                        {qcReport.defects.length} 处
                      </div>
                    </div>
                  </div>

                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 6,
                        flexWrap: "wrap",
                        fontSize: 10.5,
                      }}
                    >
                      <div style={{ display: "inline-flex", gap: 4 }}>
                        <button
                          type="button"
                          className={waveTool === "select" ? "cta-cyan" : ""}
                          onClick={() => setWaveTool("select")}
                          style={{ fontSize: 10.5, padding: "2px 8px" }}
                        >
                          框选乐句
                        </button>
                        <button
                          type="button"
                          className={waveTool === "brush" ? "cta-cyan" : ""}
                          onClick={() => {
                            setShowPitchOverlay(true);
                            setWaveTool("brush");
                          }}
                          style={{ fontSize: 10.5, padding: "2px 8px" }}
                        >
                          音高画笔 {hasActivePitchBrush ? "●" : ""}
                        </button>
                      </div>
                      <div style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
                        <button
                          type="button"
                          onClick={autoFixOctaveJumpsInWindow}
                          style={{ fontSize: 10, padding: "2px 7px" }}
                          title="自动检测当前绿框内偏离乐句中位音高 >= 9.5 半音的八度跳变并标记画笔拉回"
                        >
                          自动拉回八度
                        </button>
                        {hasActivePitchBrush && (
                          <button
                            type="button"
                            onClick={resetPitchBrush}
                            style={{ fontSize: 10, padding: "2px 7px" }}
                          >
                            归零画笔
                          </button>
                        )}
                      </div>
                    </div>
                    <canvas
                      ref={waveCanvasRef}
                      style={{
                        width: "100%",
                        height: 96,
                        borderRadius: 6,
                        cursor: waveTool === "brush" ? "ns-resize" : "crosshair",
                        border: "1px solid var(--line-subtle)",
                        display: "block",
                        touchAction: "none",
                      }}
                      title={
                        waveTool === "brush"
                          ? "在绿色精修窗口内按住拖拽即可直接绘制目标 F0 音高轨迹（翠绿线）"
                          : "按住拖拽框选任意目标乐句；单击红/橙色破音区间自动填充建议修复参数"
                      }
                      onPointerDown={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                        const sec = ratio * qcReport.duration_sec;
                        e.currentTarget.setPointerCapture(e.pointerId);
                        if (waveTool === "brush") {
                          canvasDragRef.current = {
                            mode: "brush",
                            anchorX: e.clientX,
                            anchorSec: sec,
                            moved: true,
                          };
                          paintPitchBrushAt(e.clientX, e.clientY, rect);
                        } else {
                          canvasDragRef.current = {
                            mode: "select",
                            anchorX: e.clientX,
                            anchorSec: sec,
                            moved: false,
                          };
                        }
                      }}
                      onPointerMove={(e) => {
                        const drag = canvasDragRef.current;
                        if (!drag) return;
                        const rect = e.currentTarget.getBoundingClientRect();
                        if (drag.mode === "brush") {
                          paintPitchBrushAt(e.clientX, e.clientY, rect);
                        } else if (Math.abs(e.clientX - drag.anchorX) >= 4) {
                          drag.moved = true;
                          const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                          const curSec = ratio * qcReport.duration_sec;
                          setDragRange({
                            startSec: Math.min(drag.anchorSec, curSec),
                            endSec: Math.max(drag.anchorSec, curSec),
                          });
                        }
                      }}
                      onPointerUp={(e) => {
                        const drag = canvasDragRef.current;
                        canvasDragRef.current = null;
                        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                          e.currentTarget.releasePointerCapture(e.pointerId);
                        }
                        if (!drag) return;
                        if (drag.mode === "select") {
                          const rect = e.currentTarget.getBoundingClientRect();
                          const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
                          const curSec = ratio * qcReport.duration_sec;
                          setDragRange(null);
                          if (drag.moved && Math.abs(curSec - drag.anchorSec) >= 0.08) {
                            const s = Number(Math.max(0, Math.min(drag.anchorSec, curSec)).toFixed(3));
                            const end = Number(
                              Math.min(qcReport.duration_sec, Math.max(drag.anchorSec, curSec)).toFixed(3)
                            );
                            setSelectedDefectId(null);
                            resetPitchBrush();
                            setPatchReq((prev) => ({ ...prev, start_sec: s, end_sec: end }));
                          } else {
                            const hit = qcReport.defects.find(
                              (d) => curSec >= d.start_sec - 0.15 && curSec <= d.end_sec + 0.15
                            );
                            if (hit) {
                              selectDefect(hit);
                            } else {
                              setSelectedDefectId(null);
                              resetPitchBrush();
                              setPatchReq((prev) => ({
                                ...prev,
                                start_sec: Number(Math.max(0, curSec - 0.4).toFixed(3)),
                                end_sec: Number(Math.min(qcReport.duration_sec, curSec + 0.4).toFixed(3)),
                              }));
                            }
                          }
                        }
                      }}
                      onPointerCancel={() => {
                        canvasDragRef.current = null;
                        setDragRange(null);
                      }}
                    />
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, fontSize: 10, color: "var(--ink-muted)", flexWrap: "wrap" }}>
                      <span>青：峰值 · 金：原 F0 · 翠绿：画笔目标 F0 · 玫红：八度跳变 · 绿框：精修窗</span>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={showPitchOverlay}
                            onChange={(e) => setShowPitchOverlay(e.target.checked)}
                          />
                          <span>F0 曲线</span>
                        </label>
                        {vocalPitchOverlay && vocalPitchOverlay.voiced_ratio > 0 && (
                          <span className="mono" style={{ color: "#fbbf24" }}>
                            {midiToNoteLabel(vocalPitchOverlay.min_midi + 2)}–{midiToNoteLabel(vocalPitchOverlay.max_midi - 2)} ({vocalPitchOverlay.backend})
                          </span>
                        )}
                        <span className="mono">{fmtSec(patchReq.start_sec)} – {fmtSec(patchReq.end_sec)}</span>
                        <button
                          type="button"
                          className="ghost-btn"
                          style={{ padding: "2px 7px", fontSize: 10 }}
                          onClick={async () => {
                            try {
                              const picked = await open({
                                multiple: false,
                                filters: [{ name: "Lyrics", extensions: ["lrc", "srt", "txt"] }],
                              });
                              if (typeof picked === "string" && picked.trim()) {
                                const parsed = await invoke<ParsedLyrics>("parse_lyrics_input", {
                                  path: picked,
                                  rawText: null,
                                  durationHintSec: qcReport.duration_sec,
                                });
                                setMode1LyricsPath(picked);
                                setMode1Lyrics(parsed);
                                setCtcConsonantMask([]);
                                setCtcLrcText(null);
                                setCtcAssText(null);
                                setCtcAlignSummary(null);
                                onToast(`已载入 ${parsed.lines.length} 句歌词 (${parsed.format.toUpperCase()})`);
                              }
                            } catch (err) {
                              onToast(`歌词解析失败：${String(err)}`, true);
                            }
                          }}
                        >
                          {mode1Lyrics ? `歌词 ${mode1Lyrics.lines.length} 句` : "+ 载入 .lrc/.srt 歌词"}
                        </button>
                        <button
                          type="button"
                          className="ghost-btn"
                          style={{ padding: "2px 7px", fontSize: 10 }}
                          onClick={() => setCtcPlainTextOpen((v) => !v)}
                        >
                          {ctcPlainTextOpen ? "收起 CTC 打轴" : "CTC 纯文本打轴"}
                        </button>
                        {ctcAlignSummary && (
                          <span className="mono" style={{ fontSize: 10, color: "#34d399" }}>
                            {ctcAlignSummary}
                          </span>
                        )}
                        {mode1Lyrics && (
                          <>
                            <button
                              type="button"
                              className="ghost-btn"
                              style={{ padding: "2px 6px", fontSize: 10, color: "#7dd3fc" }}
                              title="导出 Bilibili/YouTube/FFmpeg 逐字卡拉OK .ass 字幕（自动含 [A]/[B]/[合] 双色样式与 CTC 逐词 \\kf 进度）"
                              onClick={async () => {
                                try {
                                  const outPath = await save({
                                    defaultPath: "veora_karaoke.ass",
                                    filters: [{ name: "ASS Karaoke Subtitle", extensions: ["ass"] }],
                                  });
                                  if (typeof outPath !== "string" || !outPath.trim()) return;
                                  const res = await invoke<{ output_path: string; lines: number; bytes: number }>(
                                    "export_lyrics_subtitle_cmd",
                                    {
                                      parsedLyrics: mode1Lyrics,
                                      format: "ass",
                                      outputPath: outPath,
                                      title: "Veora AI Cover",
                                      assOverride: ctcAssText,
                                    },
                                  );
                                  onToast(`卡拉OK字幕已导出：${res.lines} 句 (${fmtBytes(res.bytes)})`);
                                } catch (err) {
                                  onToast(`ASS 导出失败：${String(err)}`, true);
                                }
                              }}
                            >
                              导出 .ASS
                            </button>
                            <button
                              type="button"
                              className="ghost-btn"
                              style={{ padding: "2px 6px", fontSize: 10 }}
                              title="导出标准 .lrc 时间轴歌词"
                              onClick={async () => {
                                try {
                                  const outPath = await save({
                                    defaultPath: "veora_lyrics.lrc",
                                    filters: [{ name: "LRC Lyrics", extensions: ["lrc"] }],
                                  });
                                  if (typeof outPath !== "string" || !outPath.trim()) return;
                                  const res = await invoke<{ output_path: string; lines: number; bytes: number }>(
                                    "export_lyrics_subtitle_cmd",
                                    {
                                      parsedLyrics: mode1Lyrics,
                                      format: "lrc",
                                      outputPath: outPath,
                                      title: null,
                                      assOverride: null,
                                    },
                                  );
                                  onToast(`LRC 歌词已导出：${res.lines} 句 (${fmtBytes(res.bytes)})`);
                                } catch (err) {
                                  onToast(`LRC 导出失败：${String(err)}`, true);
                                }
                              }}
                            >
                              导出 .LRC
                            </button>
                            <button
                              type="button"
                              className="ghost-btn"
                              style={{ padding: "2px 6px", fontSize: 10 }}
                              onClick={() => {
                                setMode1LyricsPath("");
                                setMode1Lyrics(null);
                                setCtcAlignSummary(null);
                                setCtcConsonantMask([]);
                                setCtcLrcText(null);
                                setCtcAssText(null);
                              }}
                            >
                              清除歌词
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                  </div>

                  {ctcPlainTextOpen && (
                    <div
                      style={{
                        marginTop: 6,
                        padding: 8,
                        border: "1px solid rgba(52,211,153,0.28)",
                        borderRadius: 6,
                        background: "rgba(15,23,42,0.55)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 6,
                      }}
                    >
                      <textarea
                        rows={3}
                        placeholder="粘贴纯文本歌词（支持每行开头 [A]/[B]/[合] 标签），本地 Wav2Vec2/HuBERT CTC ONNX 自动生成毫秒级时间轴与清辅音保护掩码..."
                        value={ctcPlainText}
                        onChange={(e) => setCtcPlainText(e.target.value)}
                        style={{
                          width: "100%",
                          fontSize: 11,
                          padding: "5px 7px",
                          background: "rgba(2,6,23,0.7)",
                          color: "#e2e8f0",
                          border: "1px solid rgba(148,163,184,0.25)",
                          borderRadius: 4,
                        }}
                      />
                      <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
                        <button
                          type="button"
                          disabled={ctcAlignBusy || !vocalPath.trim() || !ctcPlainText.trim()}
                          style={{ fontSize: 10.5, padding: "3px 9px" }}
                          onClick={async () => {
                            setCtcAlignBusy(true);
                            try {
                              const res = await invoke<LocalOnnxCtcAlignResult>(
                                "align_lyrics_local_onnx_cmd",
                                {
                                  audioPath: vocalPath,
                                  plainLyrics: ctcPlainText,
                                },
                              );
                              setMode1Lyrics(res.parsed_lyrics);
                              setMode1LyricsPath("(local-onnx:ctc)");
                              setCtcConsonantMask(
                                res.consonant_mask.map((s) => [s.start_sec, s.end_sec]),
                              );
                              setCtcLrcText(res.lrc_text || null);
                              setCtcAssText(res.ass_text || null);
                              setCtcAlignSummary(
                                `CTC ${Math.round(res.avg_confidence * 100)}% · 清辅音掩码 ${res.consonant_mask.length} 段`,
                              );
                              setCtcPlainTextOpen(false);
                              onToast(
                                `CTC 打轴完成：${res.parsed_lyrics.lines.length} 句 / ${res.consonant_mask.length} 段清辅音保护掩码 (${res.elapsed_ms} ms)`,
                              );
                            } catch (err) {
                              onToast(`CTC 自动打轴失败：${String(err)}`, true);
                            } finally {
                              setCtcAlignBusy(false);
                            }
                          }}
                        >
                          {ctcAlignBusy ? "对齐中..." : "执行本地 CTC 强迫对齐"}
                        </button>
                      </div>
                    </div>
                  )}

                  {mode1Lyrics && mode1Lyrics.lines.length > 0 && (
                    <div
                      style={{
                        maxHeight: 132,
                        overflowY: "auto",
                        border: "1px solid rgba(148,163,184,0.18)",
                        borderRadius: 6,
                        padding: "4px 6px",
                        marginBottom: 8,
                        background: "rgba(15,23,42,0.45)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 3,
                      }}
                    >
                      <div className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)", display: "flex", justifyContent: "space-between" }}>
                        <span>歌词乐句定位（点击任意一句直接框选精修窗口）</span>
                        <span>{mode1LyricsPath.split(/[\\/]/).pop()}</span>
                      </div>
                      {mode1Lyrics.lines.map((line) => {
                        const defectCount = qcReport.defects.filter(
                          (d) => d.end_sec >= line.start_sec && d.start_sec <= line.end_sec
                        ).length;
                        const isActive =
                          Math.abs(patchReq.start_sec - line.start_sec) < 0.05 &&
                          Math.abs(patchReq.end_sec - line.end_sec) < 0.05;
                        return (
                          <button
                            key={line.index}
                            type="button"
                            onClick={() => {
                              setPatchReq((prev) => ({
                                ...prev,
                                start_sec: Number(line.start_sec.toFixed(2)),
                                end_sec: Number(Math.max(line.end_sec, line.start_sec + 0.25).toFixed(2)),
                              }));
                            }}
                            style={{
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                              gap: 8,
                              textAlign: "left",
                              padding: "3px 6px",
                              borderRadius: 4,
                              border: isActive
                                ? "1px solid rgba(56,189,248,0.65)"
                                : "1px solid transparent",
                              background: isActive
                                ? "rgba(56,189,248,0.15)"
                                : defectCount > 0
                                ? "rgba(239,68,68,0.10)"
                                : "transparent",
                              color: "var(--ink-primary)",
                              cursor: "pointer",
                              fontSize: 11,
                            }}
                          >
                            <span style={{ display: "flex", alignItems: "center", gap: 6, overflow: "hidden" }}>
                              <span className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)", flexShrink: 0 }}>
                                {fmtSec(line.start_sec)}
                              </span>
                              {line.speaker_tag && (
                                <span className="tm-badge" style={{ fontSize: 9, padding: "1px 4px" }}>
                                  {line.speaker_tag === "lead_a" ? "A" : line.speaker_tag === "lead_b" ? "B" : "合"}
                                </span>
                              )}
                              <span style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                                {line.text}
                              </span>
                            </span>
                            {defectCount > 0 && (
                              <span className="tm-badge danger" style={{ fontSize: 9.5, flexShrink: 0 }}>
                                {defectCount} 缺陷
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {qcReport.defects.length > 0 ? (
                    <div className="tm-list">
                      {qcReport.defects.map((d) => {
                        const matchedLyric = findLyricForWindow(mode1Lyrics, d.start_sec, d.end_sec);
                        return (
                        <div
                          key={d.id}
                          className={`tm-list-item ${selectedDefectId === d.id ? "selected" : ""}`}
                          onClick={() => selectDefect(d)}
                          style={{ cursor: "pointer" }}
                        >
                          <div>
                            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                              <span className="tm-badge danger">{DEFECT_LABEL[d.kind]}</span>
                              <span className="mono" style={{ fontSize: 11 }}>
                                {fmtSec(d.start_sec)} → {fmtSec(d.end_sec)}
                              </span>
                              {matchedLyric && (
                                <span style={{ fontSize: 11, color: "#7dd3fc" }}>
                                  「{matchedLyric.text}」
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 11, color: "var(--ink-secondary)", marginTop: 3 }}>
                              {d.summary}
                            </div>
                          </div>
                          <span className="mono" style={{ fontSize: 11, color: "#ff9c9c" }}>
                            sev {(d.severity * 100).toFixed(0)}%
                          </span>
                        </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div style={{ fontSize: 11.5, color: "#7dffb0" }}>
                      未检出八度破音、削波爆音、刺耳齿音或断声撕裂，可直接母带导出。
                    </div>
                  )}
                </>
              )}
            </div>

            <div className="tm-card">
              <div className="lab-section-title">
                <span>手术级局部窗口精修（Hann 交叉淡入淡出 · 窗口外逐比特零损伤）</span>
              </div>
              <div className="tm-grid-2">
                <label style={{ fontSize: 11 }}>
                  起点 (s)
                  <input
                    type="number"
                    step={0.05}
                    value={patchReq.start_sec}
                    onChange={(e) => setPatchReq({ ...patchReq, start_sec: Number(e.target.value) })}
                    style={{ width: "100%", marginTop: 3, padding: "4px 6px" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  终点 (s)
                  <input
                    type="number"
                    step={0.05}
                    value={patchReq.end_sec}
                    onChange={(e) => setPatchReq({ ...patchReq, end_sec: Number(e.target.value) })}
                    style={{ width: "100%", marginTop: 3, padding: "4px 6px" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  去削波强度 ({patchReq.declip_strength.toFixed(2)})
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={patchReq.declip_strength}
                    onChange={(e) => setPatchReq({ ...patchReq, declip_strength: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  去齿音强度 ({patchReq.deess_amount.toFixed(2)})
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={patchReq.deess_amount}
                    onChange={(e) => setPatchReq({ ...patchReq, deess_amount: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span>局部移调 ({patchReq.pitch_shift_semitones.toFixed(1)} st)</span>
                    <span style={{ display: "inline-flex", gap: 3 }}>
                      {[-12, 0, 12].map((st) => (
                        <button
                          key={st}
                          type="button"
                          onClick={() => setPatchReq({ ...patchReq, pitch_shift_semitones: st })}
                          style={{ fontSize: 9.5, padding: "1px 4px", lineHeight: 1.2 }}
                        >
                          {st > 0 ? `+${st}` : `${st}`}
                        </button>
                      ))}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-12}
                    max={12}
                    step={0.5}
                    value={patchReq.pitch_shift_semitones}
                    onChange={(e) =>
                      setPatchReq({ ...patchReq, pitch_shift_semitones: Number(e.target.value) })
                    }
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  局部增益 ({patchReq.gain_db.toFixed(1)} dB)
                  <input
                    type="range"
                    min={-12}
                    max={6}
                    step={0.5}
                    value={patchReq.gain_db}
                    onChange={(e) => setPatchReq({ ...patchReq, gain_db: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  共振峰偏移 ({patchReq.formant_shift.toFixed(2)}×)
                  <input
                    type="range"
                    min={0.75}
                    max={1.25}
                    step={0.01}
                    value={patchReq.formant_shift}
                    onChange={(e) => setPatchReq({ ...patchReq, formant_shift: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  辅音保护 ({patchReq.protect.toFixed(2)}) · 淡变 {patchReq.crossfade_ms.toFixed(0)}ms
                  <input
                    type="range"
                    min={0}
                    max={0.5}
                    step={0.02}
                    value={patchReq.protect}
                    onChange={(e) => setPatchReq({ ...patchReq, protect: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
              </div>

              <div className="tm-row">
                <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 11 }}>
                  <input
                    type="checkbox"
                    checked={patchReq.resynth_with_voice}
                    onChange={(e) => setPatchReq({ ...patchReq, resynth_with_voice: e.target.checked })}
                  />
                  启用 ±1.5s 音色胶囊局部重绘
                </label>
                <button
                  onClick={async () => {
                    const p = await open({
                      multiple: false,
                      filters: [{ name: "Studio RVC v2 (.pth)", extensions: ["pth"] }],
                    });
                    if (typeof p === "string") {
                      setPatchReq((prev) => ({
                        ...prev,
                        resynth_with_voice: true,
                        neural_model_path: p,
                      }));
                    }
                  }}
                >
                  {patchReq.neural_model_path ? "已选 .pth" : "选择 RVC .pth"}
                </button>
                <button
                  onClick={async () => {
                    const p = await open({
                      multiple: false,
                      filters: [{ name: "Veora Voice DNA", extensions: ["vvoice"] }],
                    });
                    if (typeof p === "string") setCapsulePath(p);
                  }}
                >
                  选择 .vvoice
                </button>
              </div>

              <div className="tm-row" style={{ flexWrap: "wrap" }}>
                <button
                  className="cta-amber"
                  onClick={runQuickSurgicalPatch}
                  disabled={patchBusy || !vocalPath}
                  style={{ flex: 1, minWidth: 165 }}
                  title="零弹窗直接精修当前乐句并压入撤销栈，立即可 A/B 盲听对比"
                >
                  <Wrench size={12} /> {patchBusy ? "正在单句精修..." : "一键单句快速精修"}
                </button>
                <button onClick={runSurgicalPatch} disabled={patchBusy || !vocalPath}>
                  另存精修 WAV
                </button>
                <button
                  onClick={runBatchAutoPatch}
                  disabled={patchBusy || !qcReport || qcReport.defects.length === 0}
                >
                  <Sparkles size={12} /> 批量精修破音
                </button>
              </div>

              {patchHistory.length > 1 && (
                <div className="tm-row" style={{ fontSize: 11, justifyContent: "space-between" }}>
                  <span className="mono" style={{ color: "var(--ink-secondary)" }}>
                    快照栈 {historyIdx + 1}/{patchHistory.length}：{patchHistory[historyIdx]?.label}
                  </span>
                  <div style={{ display: "flex", gap: 4 }}>
                    <button
                      onClick={() => applyHistorySnapshot(historyIdx - 1)}
                      disabled={historyIdx <= 0 || patchBusy}
                    >
                      撤销
                    </button>
                    <button
                      onClick={() => applyHistorySnapshot(historyIdx + 1)}
                      disabled={historyIdx >= patchHistory.length - 1 || patchBusy}
                    >
                      重做
                    </button>
                  </div>
                </div>
              )}

              {batchPatchResult && (
                <div style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                  批量自动精修：<span className="mono">{batchPatchResult.defects_patched}/{batchPatchResult.defects_targeted}</span> 处 · 健康度{" "}
                  <span className="mono">
                    {batchPatchResult.before.health_score.toFixed(1)} → {batchPatchResult.after.health_score.toFixed(1)}
                  </span>
                </div>
              )}

              {(patchResult || batchPatchResult) && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {patchResult && (<div style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                    局部重绘引擎：<span className="mono">{patchResult.backend_used}</span> · 健康度{" "}
                    <span className="mono">
                      {patchResult.before.health_score.toFixed(1)} → {patchResult.after.health_score.toFixed(1)}
                    </span>
                  </div>)}
                  {patchedOutPath && (
                    <div className="tm-row" style={{ fontSize: 11 }}>
                      <button
                        className={abPlaying === "a" ? "cta-cyan" : ""}
                        onClick={() => playAbSide("a")}
                        disabled={abLoading}
                      >
                        {abBlind && !abRevealed ? "试听 X" : "试听 A (修补前)"}
                      </button>
                      <button
                        className={abPlaying === "b" ? "cta-cyan" : ""}
                        onClick={() => playAbSide("b")}
                        disabled={abLoading}
                      >
                        {abBlind && !abRevealed ? "试听 Y" : "试听 B (修补后)"}
                      </button>
                      {abPlaying && <button onClick={stopAbPlayback}>停止</button>}
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        <input
                          type="checkbox"
                          checked={abBlind}
                          onChange={(e) => {
                            const on = e.target.checked;
                            setAbBlind(on);
                            setAbRevealed(false);
                            if (on) setAbBlindSwap(Math.random() >= 0.5);
                          }}
                        />
                        盲听 X/Y
                      </label>
                      <label
                        style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                        title="按 BS.1770-4 积分响度自动对齐 A/B 试听电平（±12 dB 安全限幅），避免响度错觉误判音质"
                      >
                        <input
                          type="checkbox"
                          checked={abLufsMatched}
                          onChange={(e) => setAbLufsMatched(e.target.checked)}
                        />
                        响度对齐 (LUFS)
                      </label>
                      {mode1BackingPath.trim() && (
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          <input
                            type="checkbox"
                            checked={abWithBacking}
                            onChange={(e) => setAbWithBacking(e.target.checked)}
                          />
                          叠合伴奏试听
                        </label>
                      )}
                      {abLufsInfo && (!abBlind || abRevealed) && (
                        <span className="mono" style={{ fontSize: 10, color: "#8be9ff" }}>
                          A {abLufsInfo.aLufs.toFixed(1)} / B {abLufsInfo.bLufs.toFixed(1)} LUFS
                          {abLufsMatched
                            ? ` (B补偿 ${abLufsInfo.matchGainBDb >= 0 ? "+" : ""}${abLufsInfo.matchGainBDb.toFixed(1)} dB)`
                            : ""}
                        </span>
                      )}
                      {abLufsInfo && abBlind && !abRevealed && abLufsMatched && (
                        <span className="mono" style={{ fontSize: 10, color: "#8be9ff" }}>
                          LUFS 已对齐
                        </span>
                      )}
                      {abBlind && !abRevealed && (
                        <button onClick={() => setAbRevealed(true)}>揭晓</button>
                      )}
                      {abBlind && abRevealed && (
                        <span className="mono" style={{ color: "#7dffb0" }}>
                          X={abBlindSwap ? "修补后" : "修补前"} / Y={abBlindSwap ? "修补前" : "修补后"}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              )}

              {patchResult && patchResult.warnings.length > 0 && (
                <div className="tm-warning-box">
                  {patchResult.warnings.map((w, i) => (
                    <div key={i} style={{ display: "flex", gap: 6 }}>
                      <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 1 }} />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              {(patchedOutPath || vocalPath) && (
                <div
                  style={{
                    border: "1px solid var(--border-subtle)",
                    borderRadius: 6,
                    padding: "7px 9px",
                    background: "rgba(10, 18, 28, 0.54)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  <div className="tm-row" style={{ justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ fontWeight: 600 }}>Mode 1 · 原曲伴奏同步试听与一键重混母带</span>
                    <button onClick={pickMode1Backing}>
                      <FolderOpen size={11} /> {mode1BackingPath ? "更换伴奏轨" : "载入原曲伴奏"}
                    </button>
                  </div>
                  {mode1BackingPath && (
                    <>
                      <div className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        伴奏轨：{mode1BackingPath}
                      </div>
                      <div className="tm-row" style={{ fontSize: 11, flexWrap: "wrap", gap: 8 }}>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          人声 <span className="mono">{remixVocalGainDb >= 0 ? `+${remixVocalGainDb.toFixed(1)}` : remixVocalGainDb.toFixed(1)} dB</span>
                          <input
                            type="range"
                            min={-12}
                            max={12}
                            step={0.5}
                            value={remixVocalGainDb}
                            onChange={(e) => setRemixVocalGainDb(Number(e.target.value))}
                            style={{ width: 64 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          伴奏 <span className="mono">{remixBackingGainDb >= 0 ? `+${remixBackingGainDb.toFixed(1)}` : remixBackingGainDb.toFixed(1)} dB</span>
                          <input
                            type="range"
                            min={-18}
                            max={6}
                            step={0.5}
                            value={remixBackingGainDb}
                            onChange={(e) => setRemixBackingGainDb(Number(e.target.value))}
                            style={{ width: 64 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          空间混响 <span className="mono">{Math.round(remixReverbWet * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={0.4}
                            step={0.02}
                            value={remixReverbWet}
                            onChange={(e) => {
                              setRemixReverbWet(Number(e.target.value));
                              setRemixMixProfile("custom");
                            }}
                            style={{ width: 58 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="一键套用录音棚流派混音模板，自动联动推子骑乘、2x 模拟暖声、节拍同步延迟与 M/S 避让参数">
                          风格预设
                          <select
                            value={remixMixProfile}
                            onChange={(e) => {
                              const p = e.target.value as StudioMixProfile;
                              setRemixMixProfile(p);
                              const recipes: Record<Exclude<StudioMixProfile, "custom">, {
                                rev: number; breath: number; comp: number; pres: number; plos: number; deess: number;
                                rider: number; warmth: number; deharsh: number; tuner: number; dbl: number; dly: number; sync: DelaySyncMode; ms: boolean; pck: number;
                              }> = {
                                clean_studio: { rev: 0.12, breath: 0.30, comp: 0.35, pres: 0.5, plos: 0.45, deess: 0.35, rider: 0.35, warmth: 0.20, deharsh: 0.20, tuner: 0.0, dbl: 0.10, dly: 0.0, sync: "free_ms", ms: true, pck: 2.0 },
                                pop_radio: { rev: 0.16, breath: 0.50, comp: 0.60, pres: 1.8, plos: 0.55, deess: 0.45, rider: 0.70, warmth: 0.45, deharsh: 0.35, tuner: 0.45, dbl: 0.35, dly: 0.24, sync: "dotted_eighth", ms: true, pck: 3.0 },
                                anime_jpop: { rev: 0.14, breath: 0.40, comp: 0.65, pres: 2.5, plos: 0.50, deess: 0.50, rider: 0.75, warmth: 0.35, deharsh: 0.45, tuner: 0.55, dbl: 0.45, dly: 0.28, sync: "eighth", ms: true, pck: 3.4 },
                                ballad_intimate: { rev: 0.26, breath: 0.15, comp: 0.30, pres: 0.6, plos: 0.50, deess: 0.30, rider: 0.45, warmth: 0.60, deharsh: 0.25, tuner: 0.25, dbl: 0.15, dly: 0.22, sync: "quarter", ms: true, pck: 1.8 },
                                rock_arena: { rev: 0.20, breath: 0.60, comp: 0.75, pres: 2.2, plos: 0.60, deess: 0.40, rider: 0.85, warmth: 0.70, deharsh: 0.30, tuner: 0.35, dbl: 0.50, dly: 0.30, sync: "dotted_eighth", ms: true, pck: 4.0 },
                              };
                              if (p !== "custom") {
                                const r = recipes[p];
                                setRemixReverbWet(r.rev);
                                setRemixBreathControl(r.breath);
                                setRemixCompAmount(r.comp);
                                setRemixPresenceDb(r.pres);
                                setRemixPlosiveGuard(r.plos);
                                setRemixDeesserAmount(r.deess);
                                setRemixVocalRider(r.rider);
                                setRemixVocalWarmth(r.warmth);
                                setRemixVocalDeharsh(r.deharsh);
                                setRemixVocalTuner(r.tuner);
                                setRemixStereoDoubler(r.dbl);
                                setRemixDelayThrow(r.dly);
                                setRemixDelaySyncMode(r.sync);
                                setRemixMidSidePocket(r.ms);
                                setRemixPocketDepthDb(r.pck);
                              }
                            }}
                            style={{ fontSize: 10.5, padding: "2px 4px" }}
                          >
                            <option value="custom">手动微调</option>
                            <option value="clean_studio">录音棚原声</option>
                            <option value="pop_radio">流行电台 Pop</option>
                            <option value="anime_jpop">日系燃曲 Anime</option>
                            <option value="ballad_intimate">抒情民谣 Ballad</option>
                            <option value="rock_arena">摇滚现场 Rock</option>
                          </select>
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          自动和声
                          <select
                            value={remixHarmonyMode}
                            onChange={(e) => setRemixHarmonyMode(e.target.value as StudioHarmonyMode)}
                            style={{ fontSize: 10.5, padding: "2px 4px" }}
                          >
                            <option value="off">关闭</option>
                            <option value="diatonic_third_above">自然三度上</option>
                            <option value="diatonic_third_below">自然三度下</option>
                            <option value="octave_double">八度双声部</option>
                            <option value="third_and_octave">三度+八度合唱</option>
                          </select>
                        </label>
                        {remixHarmonyMode !== "off" && (
                          <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                            和声 <span className="mono">{remixHarmonyGainDb >= 0 ? `+${remixHarmonyGainDb.toFixed(1)}` : remixHarmonyGainDb.toFixed(1)} dB</span>
                            <input
                              type="range"
                              min={-24}
                              max={3}
                              step={0.5}
                              value={remixHarmonyGainDb}
                              onChange={(e) => setRemixHarmonyGainDb(Number(e.target.value))}
                              style={{ width: 60 }}
                            />
                          </label>
                        )}
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="负值抑制换气呼吸声，正值提升 7.5kHz 气声空气感">
                          气声/呼吸 <span className="mono">{remixBreathControl >= 0 ? `+${Math.round(remixBreathControl * 100)}%` : `${Math.round(remixBreathControl * 100)}%`}</span>
                          <input
                            type="range"
                            min={-1}
                            max={1}
                            step={0.05}
                            value={remixBreathControl}
                            onChange={(e) => { setRemixBreathControl(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 62 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="Soft-Knee 人声动态压缩，让干声紧贴伴奏不发飘">
                          压缩 <span className="mono">{Math.round(remixCompAmount * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixCompAmount}
                            onChange={(e) => { setRemixCompAmount(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 56 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="3.2kHz 人声临场感微调">
                          临场 <span className="mono">{remixPresenceDb >= 0 ? `+${remixPresenceDb.toFixed(1)}` : remixPresenceDb.toFixed(1)} dB</span>
                          <input
                            type="range"
                            min={-4}
                            max={6}
                            step={0.5}
                            value={remixPresenceDb}
                            onChange={(e) => { setRemixPresenceDb(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 54 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="40–110 Hz 动态喷麦低频瞬态防爆抑制（最高 -18 dB，无损中高频清晰度）">
                          防喷麦 <span className="mono">{Math.round(remixPlosiveGuard * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixPlosiveGuard}
                            onChange={(e) => { setRemixPlosiveGuard(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="6.6 kHz 自适应分频去齿音强度（0% 关闭，100% 最高 -10 dB）">
                          去齿音 <span className="mono">{Math.round(remixDeesserAmount * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixDeesserAmount}
                            onChange={(e) => { setRemixDeesserAmount(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="220 Hz–7.5 kHz 限带 Haas + 反相微调制立体声人声加倍（0% 关闭）">
                          微加倍 <span className="mono">{Math.round(remixStereoDoubler * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixStereoDoubler}
                            onChange={(e) => { setRemixStereoDoubler(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="人声包络侧链闪避乒乓延迟尾音（演唱时自动闪避最高 -14 dB，句尾立体声自然绽放）">
                          延迟尾音 <span className="mono">{Math.round(remixDelayThrow * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixDelayThrow}
                            onChange={(e) => { setRemixDelayThrow(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        {remixDelayThrow > 0.01 && (
                          <>
                            <select
                              className="veora-select"
                              style={{ fontSize: 10, padding: "2px 4px" }}
                              value={remixDelaySyncMode}
                              onChange={(e) => {
                                setRemixDelaySyncMode(
                                  e.target.value as "free_ms" | "eighth" | "dotted_eighth" | "quarter"
                                );
                                setRemixMixProfile("custom");
                              }}
                              title="自动检测伴奏 BPM 并锁定乒乓延迟节拍（或切换自由 ms 手调）"
                            >
                              <option value="dotted_eighth">BPM 附点1/8</option>
                              <option value="eighth">BPM 1/8拍</option>
                              <option value="quarter">BPM 1/4拍</option>
                              <option value="free_ms">自由 ms</option>
                            </select>
                            {remixDelaySyncMode === "free_ms" && (
                              <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="乒乓延迟主拍时长 (80–640 ms，右声道自动半拍回弹)">
                                延迟 <span className="mono">{remixDelayMs}ms</span>
                                <input
                                  type="range"
                                  min={80}
                                  max={640}
                                  step={20}
                                  value={remixDelayMs}
                                  onChange={(e) => { setRemixDelayMs(Number(e.target.value)); setRemixMixProfile("custom"); }}
                                  style={{ width: 52 }}
                                />
                              </label>
                            )}
                          </>
                        )}
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="仅在伴奏 Mid 中置声道动态挖出 2.8 kHz 人声槽位，立体声 Side 吉他/合成器保持 100% 宽度不压缩">
                          <input
                            type="checkbox"
                            checked={remixMidSidePocket}
                            onChange={(e) => { setRemixMidSidePocket(e.target.checked); setRemixMixProfile("custom"); }}
                          />
                          M/S 挖槽
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="自动提取伴奏复调主调与真实标准音高 A4（如 442Hz 日系编曲），锁死音准精修与和声调式防撞音">
                          <input
                            type="checkbox"
                            checked={remixLockBackingKey}
                            onChange={(e) => setRemixLockBackingKey(e.target.checked)}
                          />
                          伴奏锁调
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="动态人声避让挖槽深度 (0–6 dB)">
                          避让 <span className="mono">-{remixPocketDepthDb.toFixed(1)}dB</span>
                          <input
                            type="range"
                            min={0}
                            max={6}
                            step={0.2}
                            value={remixPocketDepthDb}
                            onChange={(e) => { setRemixPocketDepthDb(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="自动人声推子骑乘 (0–100%)：侧链追踪伴奏与人声 150ms 响度差，在 ±4 dB 内平滑拉齐主歌/副歌平衡，静默段不抬底噪">
                          推子骑乘 <span className="mono">{Math.round(remixVocalRider * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixVocalRider}
                            onChange={(e) => { setRemixVocalRider(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="2x 过采样模拟电子管/磁带暖声激励 (0–100%)：220Hz–6.8kHz 并联偶次/奇次谐波增强与自动响度补偿，消除 AI 干声数码味">
                          模拟暖声 <span className="mono">{Math.round(remixVocalWarmth * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixVocalWarmth}
                            onChange={(e) => { setRemixVocalWarmth(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="Soothe 风格零相位动态频谱共振峰消刺 (0–100%)：精准压制 1–9.5 kHz 神经翻唱金属尖刺与鼻音共振，不损失人声空气感与中低频厚实度">
                          共振消刺 <span className="mono">{Math.round(remixVocalDeharsh * 100)}%</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixVocalDeharsh}
                            onChange={(e) => { setRemixVocalDeharsh(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="保留自然颤音的录音棚级音准微调 (0–100%)：自动识别调式、仅修正 ±55 音分内音高漂移（±8 音分死区无损），不破坏 4–7Hz 颤音与辅音">
                          音准精修 <span className="mono">{Math.round(remixVocalTuner * 100)}%</span>
                          {ctcConsonantMask.length > 0 && (
                            <span className="mono" style={{ fontSize: 9.5, color: "#7dd3fc" }} title="已自动接入 CTC 清辅音咬字保护掩码">
                              [掩码{ctcConsonantMask.length}]
                            </span>
                          )}
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={remixVocalTuner}
                            onChange={(e) => { setRemixVocalTuner(Number(e.target.value)); setRemixMixProfile("custom"); }}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="零相位实倒谱共振峰保护 (-4.0..+4.0 st)：不改变基频音高，重塑声道包络，消除跨性别/大跨度移调花栗鼠或闷糊感">
                          共振峰 <span className="mono">{remixVocalFormant >= 0 ? `+${remixVocalFormant.toFixed(1)}` : remixVocalFormant.toFixed(1)}st</span>
                          <input
                            type="range"
                            min={-4}
                            max={4}
                            step={0.2}
                            value={remixVocalFormant}
                            onChange={(e) => setRemixVocalFormant(Number(e.target.value))}
                            style={{ width: 52 }}
                          />
                        </label>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="可选参考曲目 1/3 倍频程母带音色均衡匹配（安全 ±4 dB 限幅）">
                          参考音色
                          <input
                            className="veora-input"
                            style={{ width: 130, fontSize: 10, padding: "2px 6px" }}
                            value={remixRefTonePath}
                            onChange={(e) => setRemixRefTonePath(e.target.value)}
                            placeholder="参考曲路径（可选）"
                          />
                        </label>
                        {remixRefTonePath.trim() && (
                          <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="参考音色匹配强度 (0–100%)">
                            匹配 <span className="mono">{Math.round(remixRefToneStrength * 100)}%</span>
                            <input
                              type="range"
                              min={0}
                              max={1}
                              step={0.05}
                              value={remixRefToneStrength}
                              onChange={(e) => setRemixRefToneStrength(Number(e.target.value))}
                              style={{ width: 52 }}
                            />
                          </label>
                        )}
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="可选原干声路径：乐句级 GCC-PHAT 微对齐（±40 ms 安全限幅，修复抢拍/拖拍）">
                          对齐干声
                          <input
                            className="veora-input"
                            style={{ width: 130, fontSize: 10, padding: "2px 6px" }}
                            value={remixAlignRefVocalPath}
                            onChange={(e) => setRemixAlignRefVocalPath(e.target.value)}
                            placeholder="原干声路径（可选）"
                          />
                        </label>
                        <button className="cta-cyan" onClick={runMode1BackingRemix} disabled={remixBusy}>
                          <Download size={11} /> {remixBusy ? "重混母带中..." : `一键重混导出 (${masterFormat.toUpperCase()})`}
                        </button>
                      </div>
                      {remixResult && (
                        <>
                          <div className="mono" style={{ fontSize: 10, color: remixResult.qc.compliant ? "#7dffb0" : "#fbbf24" }}>
                            已重混：{remixResult.qc.after_lufs.toFixed(1)} LUFS / {remixResult.qc.after_true_peak_dbtp.toFixed(2)} dBTP
                            {remixResult.harmony_report ? ` · 和声 ${remixResult.harmony_report.detected_scale} (${remixResult.harmony_report.harmony_gain_db >= 0 ? "+" : ""}${remixResult.harmony_report.harmony_gain_db.toFixed(1)} dB)` : ""}
                            {remixResult.expression_report ? ` · 压缩 ${remixResult.expression_report.comp_ratio.toFixed(1)}:1` : ""}
                            {remixResult.spectral_match ? ` · 参考音色 ${Math.round(remixResult.spectral_match.strength * 100)}% (${remixResult.spectral_match.max_boost_db >= 0 ? "+" : ""}${remixResult.spectral_match.max_boost_db.toFixed(1)}/${remixResult.spectral_match.max_cut_db.toFixed(1)} dB)` : ""}
                            {remixResult.timing_alignment ? ` · 乐句微对齐 ${remixResult.timing_alignment.aligned_phrases}/${remixResult.timing_alignment.total_phrases} (最大 ${remixResult.timing_alignment.max_abs_shift_ms.toFixed(1)} ms)` : ""}
                            {remixResult.space_fx_report ? ` · 空间微加倍 ${Math.round(remixResult.space_fx_report.stereo_doubler * 100)}% / 闪避延迟 ${Math.round(remixResult.space_fx_report.delay_throw * 100)}% (${remixResult.space_fx_report.detected_bpm ? `${remixResult.space_fx_report.detected_bpm.toFixed(0)} BPM · ` : ""}${Math.round(remixResult.space_fx_report.delay_time_ms)}ms)` : ""}
                            {remixResult.pocket_depth_db && remixResult.pocket_depth_db > 0.05 ? ` · 伴奏避让 ${remixResult.mid_side_pocket ? "M/S" : "L/R"} -${remixResult.pocket_depth_db.toFixed(1)}dB` : ""}
                            {remixResult.vocal_rider_report ? ` · 推子骑乘 ${Math.round(remixResult.vocal_rider_report.strength * 100)}% (${remixResult.vocal_rider_report.max_boost_db >= 0 ? "+" : ""}${remixResult.vocal_rider_report.max_boost_db.toFixed(1)}/${remixResult.vocal_rider_report.max_cut_db.toFixed(1)} dB)` : ""}
                            {remixResult.vocal_warmth_report ? ` · 模拟暖声 ${Math.round(remixResult.vocal_warmth_report.warmth * 100)}% (谐波 ${remixResult.vocal_warmth_report.harmonic_level_db.toFixed(1)} dB)` : ""}
                            {remixResult.vocal_deharsh_report?.applied ? ` · 消刺 ${Math.round(remixResult.vocal_deharsh_report.amount * 100)}% (${remixResult.vocal_deharsh_report.max_reduction_db.toFixed(1)} dB @ ${Math.round(remixResult.vocal_deharsh_report.peak_resonance_hz)} Hz)` : ""}
                            {remixResult.intonation_report ? ` · 音准 ${Math.round(remixResult.intonation_report.strength * 100)}% (${remixResult.intonation_report.detected_scale}${remixResult.intonation_report.locked_to_backing ? "🔒" : ""}, ${Math.round(remixResult.intonation_report.in_tune_before_pct)}%→${Math.round(remixResult.intonation_report.in_tune_after_pct)}%)` : ""}
                            {remixResult.backing_key ? ` · 伴奏调式 ${remixResult.backing_key.scale.label} (A4=${remixResult.backing_key.a4_hz.toFixed(1)}Hz ${remixResult.backing_key.tuning_offset_cents >= 0 ? "+" : ""}${remixResult.backing_key.tuning_offset_cents.toFixed(1)}¢)` : ""}
                            {remixResult.formant_report ? ` · 共振峰 ${remixResult.formant_report.formant_shift_semitones >= 0 ? "+" : ""}${remixResult.formant_report.formant_shift_semitones.toFixed(1)}st` : ""}
                            {remixResult.mix_profile && remixResult.mix_profile !== "custom" ? ` · 风格 ${remixResult.mix_profile}` : ""}
                            {` · ${fmtBytes(remixResult.file_size_bytes)} · ${remixResult.output_path}`}
                          </div>
                          {remixResult.spectral_match && renderSpectralDiffHud(remixResult.spectral_match)}
                        </>
                      )}
                    </>
                  )}
                </div>
              )}

              {(patchedOutPath || vocalPath) &&
                renderMasterExportStrip(
                  patchedOutPath || vocalPath,
                  patchedOutPath ? "veora_patched_vocal" : "veora_vocal_master",
                  patchedOutPath
                    ? "Mode 1 · 精修干声母带响度导出（24-bit WAV / FLAC）"
                    : "Mode 1 · 当前干声母带响度导出（24-bit WAV / FLAC）",
                  {
                    title: patchedOutPath ? "Veora Mode1 Patched Cover" : "Veora Mode1 Vocal Session",
                    master_path: remixResult?.output_path ?? masterExportResult?.output_path ?? null,
                    vocal_path: patchedOutPath || vocalPath,
                    backing_path: mode1BackingPath || null,
                    mastering_qc: remixResult?.qc ?? masterExportResult?.qc ?? null,
                    vocal_qc: qcReport,
                  }
                )}
            </div>
          </>
        )}

        {tab === "curate" && (
          <>
            <div className="tm-card">
              <div className="lab-section-title">
                <span>Mode 2 · 人工批量喂料与 67 维声纹聚类提纯</span>
                <span className="mono">{curateInputs.length} 源</span>
              </div>
              <div className="tm-row">
                <button onClick={() => pickCurateFiles(false)}>
                  <Plus size={12} /> 添加音频文件
                </button>
                <button onClick={() => pickCurateFiles(true)}>
                  <FolderOpen size={12} /> 添加文件夹
                </button>
                {curateInputs.length > 0 && (
                  <button onClick={() => setCurateInputs([])}>清空</button>
                )}
              </div>

              {curateInputs.length > 0 && (
                <div className="tm-list" style={{ maxHeight: 96 }}>
                  {curateInputs.map((p) => (
                    <div key={p} className="tm-list-item mono" style={{ fontSize: 10.5 }}>
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{p}</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="tm-grid-2">
                <label style={{ fontSize: 11 }}>
                  目标音色名称
                  <input
                    type="text"
                    value={curateVoiceName}
                    onChange={(e) => setCurateVoiceName(e.target.value)}
                    style={{ width: "100%", marginTop: 3, padding: "4px 6px" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  输出目录
                  <div style={{ display: "flex", gap: 4, marginTop: 3 }}>
                    <input
                      type="text"
                      value={curateOutDir}
                      onChange={(e) => setCurateOutDir(e.target.value)}
                      placeholder="/path/to/curated"
                      style={{ flex: 1, padding: "4px 6px" }}
                    />
                    <button
                      onClick={async () => {
                        const dir = await open({ directory: true, multiple: false });
                        if (typeof dir === "string") setCurateOutDir(dir);
                      }}
                    >
                      选择
                    </button>
                  </div>
                </label>
              </div>

              <div className="tm-grid-2">
                <label style={{ fontSize: 11 }}>
                  主说话人相似度阈值 ({(curateCfg.min_speaker_similarity * 100).toFixed(0)}%)
                  <input
                    type="range"
                    min={0.55}
                    max={0.95}
                    step={0.01}
                    value={curateCfg.min_speaker_similarity}
                    onChange={(e) =>
                      setCurateCfg({ ...curateCfg, min_speaker_similarity: Number(e.target.value) })
                    }
                    style={{ width: "100%" }}
                  />
                </label>
                <label style={{ fontSize: 11 }}>
                  最低信噪比 ({curateCfg.min_snr_db.toFixed(0)} dB)
                  <input
                    type="range"
                    min={4}
                    max={24}
                    step={1}
                    value={curateCfg.min_snr_db}
                    onChange={(e) => setCurateCfg({ ...curateCfg, min_snr_db: Number(e.target.value) })}
                    style={{ width: "100%" }}
                  />
                </label>
              </div>

              <div className="tm-row" style={{ fontSize: 11 }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={curateCfg.separate_vocals}
                    onChange={(e) => setCurateCfg({ ...curateCfg, separate_vocals: e.target.checked })}
                  />
                  预分离伴奏 (DSP)
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={curateCfg.dereverb_lead}
                    onChange={(e) => setCurateCfg({ ...curateCfg, dereverb_lead: e.target.checked })}
                  />
                  预去混响 (DSP)
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={curateCfg.deduplicate_slices ?? true}
                    onChange={(e) =>
                      setCurateCfg({ ...curateCfg, deduplicate_slices: e.target.checked })
                    }
                  />
                  智能去重 (防副歌过拟合)
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={forgeVvoice}
                    onChange={(e) => setForgeVvoice(e.target.checked)}
                  />
                  顺带蒸馏 .vvoice 试听胶囊
                </label>
                <label
                  style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                  title="仅对频谱上限低于 16.5 kHz 的有损/假无损切片调用 Local ONNX Apollo/FlashSR 重建 48 kHz 高频空气感"
                >
                  <input
                    type="checkbox"
                    checked={curateAutoBwe}
                    onChange={(e) => setCurateAutoBwe(e.target.checked)}
                  />
                  自动高频带宽扩展 (ONNX BWE)
                </label>
              </div>

              <button className="cta-cyan" onClick={runCurate} disabled={curateBusy}>
                <Sparkles size={12} /> {curateBusy ? "正在切分与声纹聚类提纯..." : "开始全自动声纹提纯并导出切片"}
              </button>
            </div>

            {mode2Events.length > 0 && (
              <div className="tm-card" style={{ gap: 6 }}>
                <div className="lab-section-title">
                  <span>实时阶段进度流 (Mode 2)</span>
                  <span className="mono">
                    {Math.round((mode2Events[mode2Events.length - 1]?.progress ?? 0) * 100)}%
                  </span>
                </div>
                <div
                  style={{
                    height: 5,
                    borderRadius: 99,
                    background: "rgba(255,255,255,0.08)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.round((mode2Events[mode2Events.length - 1]?.progress ?? 0) * 100)}%`,
                      height: "100%",
                      background: "linear-gradient(90deg, #22d3ee, #7dffb0)",
                      transition: "width 180ms ease",
                    }}
                  />
                </div>
                <div style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>
                  <strong className="mono">{mode2Events[mode2Events.length - 1]?.stage}</strong> ·{" "}
                  {mode2Events[mode2Events.length - 1]?.detail}
                </div>
              </div>
            )}

            {curateOutcome && (
              <div className="tm-card">
                <div className="lab-section-title">
                  <span>提纯战报 · {curateOutcome.voice_name}</span>
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    {curateOutcome.pre_dereverb_backend && (
                      <span className="tm-badge">
                        {curateOutcome.pre_dereverb_backend === "uvr-dereverb-neural"
                          ? "UVR-DeReverb 神经去混响"
                          : "DSP 谱去混响"}
                      </span>
                    )}
                    <span className="tm-badge neon">
                      {curateOutcome.curation.accepted_slices}/{curateOutcome.curation.candidate_slices} 保留
                    </span>
                  </div>
                </div>
                {curateOutcome.streaming_ingest && curateOutcome.streaming_ingest.energy_map.length > 0 && (
                  <div
                    style={{
                      display: "flex",
                      flexDirection: "column",
                      gap: 4,
                      padding: "6px 8px",
                      borderRadius: 6,
                      background: "rgba(15,23,42,0.45)",
                      border: "1px solid rgba(148,163,184,0.18)",
                      fontSize: 10,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", color: "#cbd5e1" }}>
                      <span>流式能量活动图谱（{curateOutcome.streaming_ingest.chunks_emitted} 分段）</span>
                      <span className="mono" style={{ color: "#38bdf8" }}>
                        已剥离静音 {curateOutcome.streaming_ingest.silence_stripped_sec.toFixed(1)}s / 原始 {curateOutcome.streaming_ingest.total_raw_sec.toFixed(1)}s
                      </span>
                    </div>
                    <div style={{ display: "flex", alignItems: "flex-end", gap: 1.5, height: 22 }}>
                      {curateOutcome.streaming_ingest.energy_map.map((v, idx) => (
                        <div
                          key={idx}
                          style={{
                            flex: 1,
                            height: `${Math.max(8, Math.round(v * 100))}%`,
                            borderRadius: 1,
                            background: v > 0.15 ? "rgba(56,189,248,0.85)" : "rgba(100,116,139,0.35)",
                          }}
                        />
                      ))}
                    </div>
                  </div>
                )}
                {curateOutcome.curation.speaker_clusters &&
                  curateOutcome.curation.speaker_clusters.length >= 2 && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        alignItems: "center",
                        gap: 6,
                        padding: "6px 8px",
                        borderRadius: 6,
                        background: "rgba(34,211,238,0.06)",
                        border: "1px solid rgba(34,211,238,0.22)",
                        fontSize: 10.5,
                      }}
                    >
                      <span style={{ color: "#67e8f9", fontWeight: 600 }}>
                        发现 {curateOutcome.curation.speaker_clusters.length} 个声纹簇（点击一键切换保留目标角色）：
                      </span>
                      {curateOutcome.curation.speaker_clusters.map((cl) => (
                        <button
                          key={cl.cluster_id}
                          className={cl.selected ? "cta-cyan" : "tm-btn-ghost"}
                          style={{ padding: "2px 8px", fontSize: 10 }}
                          disabled={curateBusy}
                          title={`代表来源: ${cl.representative_source} @ ${cl.representative_start_sec.toFixed(1)}s · 均值 SNR ${cl.mean_snr_db.toFixed(1)} dB · 簇内纯度 ${(cl.mean_intra_similarity * 100).toFixed(0)}%`}
                          onClick={() => {
                            const nextCfg = {
                              ...curateCfg,
                              target_speaker_cluster: cl.cluster_id,
                            };
                            setCurateCfg(nextCfg);
                            void runCurateWithConfig(nextCfg);
                          }}
                        >
                          #{cl.cluster_id} {cl.cluster_id === 0 ? "主说话人" : `说话人 ${cl.cluster_id + 1}`} ·{" "}
                          {cl.slice_count}段 · {cl.total_duration_sec.toFixed(1)}s
                        </button>
                      ))}
                    </div>
                  )}
                <div className="meter-grid">
                  <div className="meter-box">
                    <div className="lbl">有效干声时长</div>
                    <div className="val mono">{curateOutcome.curation.accepted_duration_sec.toFixed(1)}s</div>
                  </div>
                  <div className="meter-box">
                    <div className="lbl">平均 SNR</div>
                    <div className="val mono">{curateOutcome.curation.mean_snr_db.toFixed(1)} dB</div>
                  </div>
                  <div className="meter-box">
                    <div className="lbl">声纹纯度</div>
                    <div className="val mono">
                      {(curateOutcome.curation.mean_speaker_similarity * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
                <div style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                  剔除明细：过短 {curateOutcome.curation.rejection_breakdown.too_short} · 低信噪比{" "}
                  {curateOutcome.curation.rejection_breakdown.low_snr} · 无人声{" "}
                  {curateOutcome.curation.rejection_breakdown.low_voicing} · 削波{" "}
                  {curateOutcome.curation.rejection_breakdown.hard_clipped} · 杂音/旁白说话人{" "}
                  {curateOutcome.curation.rejection_breakdown.off_speaker_outlier} · 重复切片{" "}
                  {curateOutcome.curation.rejection_breakdown.near_duplicate ?? 0}
                </div>

                {curateOutcome.readiness && (
                  <div
                    style={{
                      marginTop: 6,
                      padding: "7px 9px",
                      borderRadius: 6,
                      border: `1px solid ${
                        curateOutcome.readiness.grade === "studio_ready"
                          ? "rgba(125,255,176,0.35)"
                          : curateOutcome.readiness.grade === "usable_with_caution"
                          ? "rgba(251,191,36,0.4)"
                          : "rgba(239,91,91,0.45)"
                      }`,
                      background: "rgba(9, 16, 24, 0.58)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 5,
                    }}
                  >
                    <div className="tm-row" style={{ justifyContent: "space-between", fontSize: 11 }}>
                      <span style={{ fontWeight: 600 }}>
                        炼丹就绪门控：
                        <span
                          className="mono"
                          style={{
                            marginLeft: 4,
                            color:
                              curateOutcome.readiness.grade === "studio_ready"
                                ? "#7dffb0"
                                : curateOutcome.readiness.grade === "usable_with_caution"
                                ? "#fbbf24"
                                : "#f87171",
                          }}
                        >
                          {curateOutcome.readiness.score}/100 (
                          {curateOutcome.readiness.grade === "studio_ready"
                            ? "录音棚级就绪"
                            : curateOutcome.readiness.grade === "usable_with_caution"
                            ? "谨慎可用"
                            : "不建议直接炼丹"}
                          )
                        </span>
                      </span>
                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                        <button
                          onClick={() => {
                            if (curateOutcome.readiness) {
                              setTrainEpochs(curateOutcome.readiness.recommended_epochs);
                              onToast(
                                `已同步推荐训练轮数：${curateOutcome.readiness.recommended_epochs} epochs`
                              );
                            }
                          }}
                        >
                          采用推荐 {curateOutcome.readiness.recommended_epochs} ep
                        </button>
                        {curateOutcome.readiness.suggested_config && (
                          <button
                            className="cta-cyan"
                            disabled={curateBusy}
                            onClick={() => {
                              const nextCfg = curateOutcome.readiness?.suggested_config;
                              if (nextCfg) {
                                setCurateCfg(nextCfg);
                                void runCurateWithConfig(nextCfg);
                              }
                            }}
                          >
                            应用推荐参数重筛
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
                      子项评分：时长 {curateOutcome.readiness.duration_score} · SNR{" "}
                      {curateOutcome.readiness.snr_score} · 声纹纯度{" "}
                      {curateOutcome.readiness.purity_score} · 有声率{" "}
                      {curateOutcome.readiness.voicing_score}
                    </div>
                    {curateOutcome.curation.spectral_ceiling && (() => {
                      const sc = curateOutcome.curation.spectral_ceiling;
                      const scColor =
                        sc.grade === "studio_fullband"
                          ? "#7dffb0"
                          : sc.grade === "lossy_transcode"
                          ? "#fbbf24"
                          : sc.grade === "narrowband_upsampled"
                          ? "#f87171"
                          : "var(--ink-secondary)";
                      const scLabel =
                        sc.grade === "studio_fullband"
                          ? "真全频 48k"
                          : sc.grade === "lossy_transcode"
                          ? "有损砖墙截断"
                          : sc.grade === "narrowband_upsampled"
                          ? "假无损/窄带升频"
                          : "频谱待定";
                      return (
                        <div
                          className="mono"
                          style={{
                            fontSize: 10,
                            display: "flex",
                            flexWrap: "wrap",
                            alignItems: "center",
                            gap: 6,
                            padding: "4px 6px",
                            borderRadius: 4,
                            background: "rgba(15, 23, 42, 0.55)",
                            border: `1px solid ${
                              sc.grade === "studio_fullband"
                                ? "rgba(125,255,176,0.28)"
                                : sc.grade === "lossy_transcode"
                                ? "rgba(251,191,36,0.35)"
                                : sc.grade === "narrowband_upsampled"
                                ? "rgba(248,113,113,0.4)"
                                : "rgba(148,163,184,0.22)"
                            }`,
                          }}
                          title={sc.summary}
                        >
                          <span style={{ color: scColor, fontWeight: 600 }}>
                            频谱上限审计：{scLabel}
                          </span>
                          <span style={{ color: "var(--ink-primary)" }}>
                            中位 {(sc.median_cutoff_hz / 1000).toFixed(1)} kHz
                          </span>
                          <span style={{ color: "var(--ink-secondary)" }}>
                            (受限 {sc.bandwidth_limited_slices}/{sc.total_audited_slices} ·{" "}
                            {(sc.bandwidth_limited_ratio * 100).toFixed(0)}%)
                          </span>
                          {sc.needs_bandwidth_extension && (
                            <span
                              style={{
                                color: "#fbbf24",
                                border: "1px solid rgba(251,191,36,0.4)",
                                borderRadius: 3,
                                padding: "0 4px",
                                fontSize: 9.5,
                              }}
                            >
                              建议带宽扩展
                            </span>
                          )}
                          {(curateOutcome.bandwidth_extended_slices ?? 0) > 0 && (
                            <span
                              style={{
                                color: "#7dffb0",
                                border: "1px solid rgba(125,255,176,0.35)",
                                borderRadius: 3,
                                padding: "0 4px",
                                fontSize: 9.5,
                              }}
                            >
                              已神经修复 {curateOutcome.bandwidth_extended_slices} 段 (
                              {curateOutcome.bandwidth_extension_backend ?? "local-onnx:bwe"})
                            </span>
                          )}
                        </div>
                      );
                    })()}
                    {curateOutcome.readiness.risks.length > 0 && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11, color: "#fbbf24" }}>
                        {curateOutcome.readiness.risks.map((risk, idx) => (
                          <div key={idx} style={{ display: "flex", gap: 5 }}>
                            <AlertTriangle size={11} style={{ flexShrink: 0, marginTop: 2 }} />
                            <span>{risk}</span>
                          </div>
                        ))}
                      </div>
                    )}
                    {curateOutcome.coverage && (
                      <div
                        style={{
                          marginTop: 4,
                          paddingTop: 6,
                          borderTop: "1px dashed rgba(148,163,184,0.22)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 5,
                        }}
                      >
                        <div className="tm-row" style={{ justifyContent: "space-between", fontSize: 10 }}>
                          <span style={{ fontWeight: 600, color: "var(--ink-primary)" }}>
                            音域与元音覆盖诊断：
                            <span className="mono" style={{ marginLeft: 4, color: "#7dd3fc" }}>
                              {curateOutcome.coverage.coverage_score}/100
                            </span>
                            {curateOutcome.coverage.min_note && curateOutcome.coverage.max_note && (
                              <span className="mono" style={{ marginLeft: 6, color: "var(--ink-secondary)" }}>
                                {curateOutcome.coverage.min_note}–{curateOutcome.coverage.max_note} (中位{" "}
                                {curateOutcome.coverage.median_note ?? "-"}, 跨度{" "}
                                {curateOutcome.coverage.span_semitones.toFixed(1)} st)
                              </span>
                            )}
                          </span>
                          <span className="mono" style={{ display: "flex", gap: 6, alignItems: "center" }}>
                            <span style={{ color: "var(--ink-secondary)" }}>
                              元音均衡 {curateOutcome.coverage.vowel_balance_score}/100
                            </span>
                            {curateOutcome.coverage.high_register_scarce && (
                              <span
                                style={{
                                  padding: "1px 5px",
                                  borderRadius: 4,
                                  background: "rgba(251,191,36,0.16)",
                                  border: "1px solid rgba(251,191,36,0.45)",
                                  color: "#fbbf24",
                                }}
                              >
                                高音区稀缺 ({(curateOutcome.coverage.high_register_ratio * 100).toFixed(0)}%)
                              </span>
                            )}
                          </span>
                        </div>
                        <div
                          style={{
                            display: "grid",
                            gridTemplateColumns: "repeat(5, minmax(0, 1fr))",
                            gap: 4,
                          }}
                        >
                          {curateOutcome.coverage.pitch_buckets.map((b) => {
                            const pct = Math.round(b.ratio * 100);
                            const isHigh = b.id === "high" || b.id === "super_high";
                            return (
                              <div
                                key={b.id}
                                style={{
                                  padding: "4px 5px",
                                  borderRadius: 4,
                                  background: "rgba(15,23,42,0.55)",
                                  border: `1px solid ${
                                    isHigh && curateOutcome.coverage?.high_register_scarce
                                      ? "rgba(251,191,36,0.35)"
                                      : "rgba(148,163,184,0.16)"
                                  }`,
                                  display: "flex",
                                  flexDirection: "column",
                                  gap: 3,
                                }}
                              >
                                <div className="tm-row" style={{ justifyContent: "space-between", fontSize: 9 }}>
                                  <span className="mono" style={{ color: "var(--ink-secondary)" }}>
                                    {b.label}
                                  </span>
                                  <span className="mono" style={{ color: isHigh ? "#facc15" : "#7dd3fc" }}>
                                    {pct}%
                                  </span>
                                </div>
                                <div
                                  style={{
                                    height: 4,
                                    borderRadius: 2,
                                    background: "rgba(148,163,184,0.18)",
                                    overflow: "hidden",
                                  }}
                                >
                                  <div
                                    style={{
                                      width: `${Math.min(100, Math.max(pct, b.voiced_sec > 0 ? 4 : 0))}%`,
                                      height: "100%",
                                      background: isHigh ? "#facc15" : "#38bdf8",
                                    }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                        <div className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
                          共振峰分布：低频胸声 {(curateOutcome.coverage.warm_formant_ratio * 100).toFixed(0)}% ·
                          中频开口元音 {(curateOutcome.coverage.mid_formant_ratio * 100).toFixed(0)}% · 高频前元音{" "}
                          {(curateOutcome.coverage.bright_formant_ratio * 100).toFixed(0)}%
                        </div>
                        {curateOutcome.coverage.suggestions.length > 0 && (
                          <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11, color: "#7dd3fc" }}>
                            {curateOutcome.coverage.suggestions.map((tip, idx) => (
                              <div key={idx} style={{ display: "flex", gap: 5 }}>
                                <AlertTriangle size={11} style={{ flexShrink: 0, marginTop: 2 }} />
                                <span>{tip}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {curateOutcome.exported_slice_paths.length > 0 && (() => {
                  const acceptedMetas = curateOutcome.curation.slices.filter((s) => s.accepted);
                  return (
                    <div
                      style={{
                        marginTop: 6,
                        paddingTop: 8,
                        borderTop: "1px solid var(--border-subtle)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 6,
                      }}
                    >
                      <div className="lab-section-title" style={{ marginBottom: 0 }}>
                        <span>保留切片试听与人工复核 ({curateOutcome.exported_slice_paths.length} 段)</span>
                        {markedExcludePaths.length > 0 && (
                          <span className="tm-badge" style={{ color: "#fbbf24" }}>
                            待剔除 {markedExcludePaths.length} 段
                          </span>
                        )}
                      </div>
                      <div className="tm-list" style={{ maxHeight: 168 }}>
                        {curateOutcome.exported_slice_paths.map((slicePath, idx) => {
                          const meta = acceptedMetas[idx];
                          const fname = slicePath.split(/[/\\]/).pop() ?? slicePath;
                          const isPlaying = playingSlicePath === slicePath;
                          const isLoading = loadingSlicePath === slicePath;
                          const isMarked = markedExcludePaths.includes(slicePath);
                          return (
                            <div
                              key={slicePath}
                              className="tm-list-item"
                              style={{
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "space-between",
                                gap: 6,
                                opacity: isMarked ? 0.55 : 1,
                                textDecoration: isMarked ? "line-through" : "none",
                              }}
                            >
                              <div style={{ minWidth: 0, flex: 1 }}>
                                <div
                                  className="mono"
                                  style={{
                                    fontSize: 10.5,
                                    overflow: "hidden",
                                    textOverflow: "ellipsis",
                                    whiteSpace: "nowrap",
                                  }}
                                  title={slicePath}
                                >
                                  {fname}
                                </div>
                                {meta && (
                                  <div
                                    className="mono"
                                    style={{ fontSize: 10, color: "var(--ink-secondary)" }}
                                  >
                                    {meta.duration_sec.toFixed(1)}s · SNR {meta.snr_db.toFixed(1)} dB · 相似度{" "}
                                    {(meta.speaker_similarity * 100).toFixed(0)}%
                                    {typeof meta.effective_cutoff_hz === "number" &&
                                      meta.effective_cutoff_hz > 0 && (
                                        <span
                                          style={{
                                            marginLeft: 4,
                                            color:
                                              meta.effective_cutoff_hz < 12000
                                                ? "#f87171"
                                                : meta.effective_cutoff_hz < 16500
                                                ? "#fbbf24"
                                                : "#7dffb0",
                                          }}
                                        >
                                          · 频顶 {(meta.effective_cutoff_hz / 1000).toFixed(1)}kHz
                                        </span>
                                      )}
                                  </div>
                                )}
                              </div>
                              <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
                                <button
                                  onClick={() => toggleSliceAudition(slicePath)}
                                  disabled={isLoading || pruneBusy}
                                  style={{
                                    fontSize: 10.5,
                                    padding: "2px 7px",
                                    color: isPlaying ? "#7dffb0" : undefined,
                                  }}
                                >
                                  {isLoading ? "载入..." : isPlaying ? "停止" : "试听"}
                                </button>
                                <button
                                  onClick={() => toggleMarkExclude(slicePath)}
                                  disabled={pruneBusy}
                                  style={{
                                    fontSize: 10.5,
                                    padding: "2px 7px",
                                    color: isMarked ? "#fbbf24" : "#f87171",
                                  }}
                                >
                                  {isMarked ? "取消" : "剔除"}
                                </button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                      {markedExcludePaths.length > 0 && (
                        <div className="tm-row">
                          <button
                            className="cta-amber"
                            onClick={applySlicePruning}
                            disabled={
                              pruneBusy ||
                              markedExcludePaths.length >= curateOutcome.exported_slice_paths.length
                            }
                            style={{ flex: 1 }}
                          >
                            {pruneBusy
                              ? "正在移出并重算训练集..."
                              : `确认剔除 ${markedExcludePaths.length} 条并更新训练集`}
                          </button>
                          <button
                            onClick={() => setMarkedExcludePaths([])}
                            disabled={pruneBusy}
                          >
                            清空标记
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })()}
                {curateOutcome.vvoice_capsule_path && hasActiveScene && onImportVvoice && (
                  <button
                    className="cta-amber"
                    onClick={() => onImportVvoice(curateOutcome.vvoice_capsule_path!)}
                  >
                    将刚蒸馏的 .vvoice 胶囊直接点亮到当前声场
                  </button>
                )}

                <div
                  style={{
                    marginTop: 8,
                    paddingTop: 8,
                    borderTop: "1px solid var(--border-subtle)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  <div className="tm-row">
                    <label style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 6 }}>
                      RVC v2 48k Epochs
                      <input
                        type="number"
                        min={50}
                        max={1000}
                        step={50}
                        value={trainEpochs}
                        onChange={(e) => setTrainEpochs(Math.max(50, Number(e.target.value)))}
                        style={{ width: 72, padding: "3px 6px" }}
                      />
                    </label>
                    <button
                      className="cta-cyan"
                      onClick={submitRemoteTrain}
                      disabled={trainBusy}
                      style={{ flex: 1 }}
                    >
                      {trainBusy ? "通信中..." : "一键提交远程 GPU 自训并自动入库"}
                    </button>
                  </div>
                  {trainJob && renderTrainTelemetryCard(trainJob, { showAutoPollToggle: true })}
                </div>
                {curateOutcome.curation.warnings.length > 0 && (
                  <div className="tm-warning-box">
                    {curateOutcome.curation.warnings.map((w, i) => (
                      <div key={i} style={{ display: "flex", gap: 6 }}>
                        <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 1 }} />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {tab === "hunter" && (
          <>
            <div className="tm-card">
              <div className="lab-section-title">
                <span>Mode 3 · 一句话全自动 AI 三级寻声瀑布流</span>
                <span className="tm-badge">L1 → L2 → L3</span>
              </div>
              <div className="tm-row">
                <input
                  type="text"
                  value={huntPrompt}
                  onChange={(e) => setHuntPrompt(e.target.value)}
                  placeholder="例如：让弦卷心唱《Idol》升2半音"
                  style={{ flex: 1, padding: "6px 8px" }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") runHunt();
                  }}
                />
                <button className="cta-cyan" onClick={runHunt} disabled={huntBusy}>
                  <Search size={12} /> {huntBusy ? "寻声中..." : "启动寻声"}
                </button>
              </div>
              <div className="tm-row" style={{ fontSize: 11 }}>
                <button
                  onClick={async () => {
                    const p = await open({
                      multiple: false,
                      filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
                    });
                    if (typeof p === "string") setHuntRefPath(p);
                  }}
                >
                  可选：挂载 15-30s 参考干声（触发 L2 秒出试听）
                </button>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    type="checkbox"
                    checked={allowOnline}
                    onChange={(e) => setAllowOnline(e.target.checked)}
                  />
                  联网检索社区音模 (HuggingFace)
                </label>
              </div>
              {huntRefPath && (
                <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>
                  参考干声: {huntRefPath}
                </div>
              )}
              <div style={{ borderTop: "1px solid var(--line-subtle)", paddingTop: 8, marginTop: 4, display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="lab-section-title">
                  <span>闭环全自动执行器（L1 直连 / L2 零样本 / L3 提纯+自训+入库+翻唱）</span>
                </div>
                <div className="tm-grid-2">
                  <div style={{ display: "flex", gap: 4 }}>
                    <input
                      type="text"
                      value={autoSongPath}
                      onChange={(e) => setAutoSongPath(e.target.value)}
                      placeholder="原曲音频路径 (.wav/.flac/.mp3)"
                      style={{ flex: 1, padding: "4px 6px", fontSize: 11 }}
                    />
                    <button
                      onClick={async () => {
                        const p = await open({
                          multiple: false,
                          filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
                        });
                        if (typeof p === "string") setAutoSongPath(p);
                      }}
                    >
                      选曲
                    </button>
                  </div>
                  <div style={{ display: "flex", gap: 4 }}>
                    <input
                      type="text"
                      value={autoOutDir}
                      onChange={(e) => setAutoOutDir(e.target.value)}
                      placeholder="输出目录"
                      style={{ flex: 1, padding: "4px 6px", fontSize: 11 }}
                    />
                    <button
                      onClick={async () => {
                        const dir = await open({ directory: true, multiple: false });
                        if (typeof dir === "string") setAutoOutDir(dir);
                      }}
                    >
                      目录
                    </button>
                  </div>
                </div>
                <div className="tm-row" style={{ fontSize: 11 }}>
                  <button
                    onClick={async () => {
                      const picked = await open({
                        multiple: true,
                        filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
                      });
                      if (Array.isArray(picked)) {
                        setAutoRawSources(picked.filter((x): x is string => typeof x === "string"));
                      } else if (typeof picked === "string") {
                        setAutoRawSources([picked]);
                      }
                    }}
                  >
                    可选 L3 原始素材 ({autoRawSources.length})
                  </button>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={allowPublicSourcing}
                      onChange={(e) => setAllowPublicSourcing(e.target.checked)}
                    />
                    L3 全网自动拉源 (yt-dlp)
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={allowAutoTrain}
                      onChange={(e) => setAllowAutoTrain(e.target.checked)}
                    />
                    L3 自动提纯+GPU 自训+入库
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={autoPreDereverb}
                      onChange={(e) => setAutoPreDereverb(e.target.checked)}
                    />
                    L3 前置去混响 (UVR/DSP)
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    自动和声
                    <select
                      value={autoHarmonyMode}
                      onChange={(e) => setAutoHarmonyMode(e.target.value as StudioHarmonyMode)}
                      style={{ fontSize: 10.5, padding: "2px 4px" }}
                    >
                      <option value="off">关闭</option>
                      <option value="diatonic_third_above">自然三度上</option>
                      <option value="diatonic_third_below">自然三度下</option>
                      <option value="octave_double">八度双声部</option>
                      <option value="third_and_octave">三度+八度合唱</option>
                    </select>
                  </label>
                  {autoHarmonyMode !== "off" && (
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      和声 <span className="mono">{autoHarmonyGainDb >= 0 ? `+${autoHarmonyGainDb.toFixed(1)}` : autoHarmonyGainDb.toFixed(1)} dB</span>
                      <input
                        type="range"
                        min={-24}
                        max={3}
                        step={0.5}
                        value={autoHarmonyGainDb}
                        onChange={(e) => setAutoHarmonyGainDb(Number(e.target.value))}
                        style={{ width: 58 }}
                      />
                    </label>
                  )}
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="负值抑制换气呼吸声，正值提升 7.5kHz 气声空气感">
                    气声/呼吸 <span className="mono">{autoBreathControl >= 0 ? `+${Math.round(autoBreathControl * 100)}%` : `${Math.round(autoBreathControl * 100)}%`}</span>
                    <input
                      type="range"
                      min={-1}
                      max={1}
                      step={0.05}
                      value={autoBreathControl}
                      onChange={(e) => { setAutoBreathControl(Number(e.target.value)); setAutoMixProfile("custom"); }}
                      style={{ width: 58 }}
                    />
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="Soft-Knee 人声动态压缩强度">
                    压缩 <span className="mono">{Math.round(autoCompAmount * 100)}%</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={autoCompAmount}
                      onChange={(e) => { setAutoCompAmount(Number(e.target.value)); setAutoMixProfile("custom"); }}
                      style={{ width: 52 }}
                    />
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="40–110 Hz 动态喷麦低频瞬态抑制">
                    防喷麦 <span className="mono">{Math.round(autoPlosiveGuard * 100)}%</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={autoPlosiveGuard}
                      onChange={(e) => { setAutoPlosiveGuard(Number(e.target.value)); setAutoMixProfile("custom"); }}
                      style={{ width: 48 }}
                    />
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="6.6 kHz 自适应分频去齿音强度">
                    去齿音 <span className="mono">{Math.round(autoDeesserAmount * 100)}%</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={autoDeesserAmount}
                      onChange={(e) => { setAutoDeesserAmount(Number(e.target.value)); setAutoMixProfile("custom"); }}
                      style={{ width: 48 }}
                    />
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }} title="全自动翻唱母带风格预设：一键开启推子骑乘 + 2x 模拟暖声 + BPM 同步延迟 + M/S 人声挖槽">
                    风格预设
                    <select
                      value={autoMixProfile}
                      onChange={(e) => {
                        const p = e.target.value as StudioMixProfile;
                        setAutoMixProfile(p);
                        const exprRecipes: Record<Exclude<StudioMixProfile, "custom">, { breath: number; comp: number; plos: number; deess: number }> = {
                          clean_studio: { breath: 0.30, comp: 0.35, plos: 0.45, deess: 0.35 },
                          pop_radio: { breath: 0.50, comp: 0.60, plos: 0.55, deess: 0.45 },
                          anime_jpop: { breath: 0.40, comp: 0.65, plos: 0.50, deess: 0.50 },
                          ballad_intimate: { breath: 0.15, comp: 0.30, plos: 0.50, deess: 0.30 },
                          rock_arena: { breath: 0.60, comp: 0.75, plos: 0.60, deess: 0.40 },
                        };
                        if (p !== "custom") {
                          const r = exprRecipes[p];
                          setAutoBreathControl(r.breath);
                          setAutoCompAmount(r.comp);
                          setAutoPlosiveGuard(r.plos);
                          setAutoDeesserAmount(r.deess);
                        }
                      }}
                      style={{ fontSize: 10.5, padding: "2px 4px" }}
                    >
                      <option value="custom">手动</option>
                      <option value="clean_studio">录音棚原声</option>
                      <option value="pop_radio">流行电台 Pop</option>
                      <option value="anime_jpop">日系燃曲 Anime</option>
                      <option value="ballad_intimate">抒情民谣 Ballad</option>
                      <option value="rock_arena">摇滚现场 Rock</option>
                    </select>
                  </label>
                  <button className="cta-cyan" onClick={runAutonomousCover} disabled={autoBusy}>
                    <Sparkles size={12} /> {autoBusy ? "全自动编排执行中..." : "一键全自动寻声并翻唱"}
                  </button>
                </div>
              </div>
            </div>

            {mode3Events.length > 0 && (
              <div className="tm-card" style={{ gap: 6 }}>
                <div className="lab-section-title">
                  <span>实时阶段进度流 (Mode 3)</span>
                  <span className="mono">
                    {Math.round((mode3Events[mode3Events.length - 1]?.progress ?? 0) * 100)}%
                  </span>
                </div>
                <div
                  style={{
                    height: 5,
                    borderRadius: 99,
                    background: "rgba(255,255,255,0.08)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.round((mode3Events[mode3Events.length - 1]?.progress ?? 0) * 100)}%`,
                      height: "100%",
                      background: "linear-gradient(90deg, #22d3ee, #7dffb0)",
                      transition: "width 180ms ease",
                    }}
                  />
                </div>
                <div className="tm-list" style={{ maxHeight: 110 }}>
                  {mode3Events.slice(-5).map((ev, i) => (
                    <div key={i} className="tm-list-item" style={{ fontSize: 10.5, padding: "3px 6px" }}>
                      <div>
                        <strong className="mono">{ev.stage}</strong>{" "}
                        <span className="tm-badge">{ev.status}</span>
                        <div style={{ color: "var(--ink-secondary)" }}>{ev.detail}</div>
                      </div>
                      <span className="mono">{Math.round(ev.progress * 100)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {autoOutcome && (
              <div className="tm-card">
                <div className="lab-section-title">
                  <span>全自动执行战报 · {autoOutcome.backend_used}</span>
                  <span className={autoOutcome.completed ? "tm-badge neon" : "tm-badge"}>
                    {autoOutcome.completed ? "闭环完成" : "待补充素材/节点"}
                  </span>
                </div>
                <div className="tm-list" style={{ maxHeight: 150 }}>
                  {autoOutcome.steps.map((s, idx) => (
                    <div key={idx} className="tm-list-item" style={{ fontSize: 11 }}>
                      <div>
                        <strong>{s.stage}</strong> <span className="tm-badge">{s.status}</span>
                        <div style={{ color: "var(--ink-secondary)", fontSize: 10.5 }}>{s.detail}</div>
                      </div>
                      <span className="mono">{s.elapsed_ms} ms</span>
                    </div>
                  ))}
                </div>
                {autoOutcome.sourcing_outcome && (
                  <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>
                    L3 自动拉源: {autoOutcome.sourcing_outcome.downloaded_files.length} 文件 ·{" "}
                    {autoOutcome.sourcing_outcome.total_duration_sec.toFixed(1)} s ({autoOutcome.sourcing_outcome.stopped_reason})
                  </div>
                )}
                {autoOutcome.master_mix_path && (
                  <div
                    className="mono"
                    style={{
                      fontSize: 10.5,
                      color: "#7dffb0",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 6,
                      flexWrap: "wrap",
                    }}
                  >
                    <span>成品母带: {autoOutcome.master_mix_path}</span>
                    {autoOutcome.master_qc && (
                      <span
                        className={`tm-badge ${autoOutcome.master_qc.compliant ? "neon" : ""}`}
                        style={{
                          color: autoOutcome.master_qc.compliant ? "#7dffb0" : "#fbbf24",
                        }}
                      >
                        {autoOutcome.master_qc.after_lufs.toFixed(1)} LUFS ·{" "}
                        {autoOutcome.master_qc.after_true_peak_dbtp.toFixed(2)} dBTP
                      </span>
                    )}
                  </div>
                )}
                {(autoOutcome.master_mix_path ||
                  autoOutcome.converted_vocal_path ||
                  autoOutcome.backing_stem_path) && (
                  <div
                    style={{
                      border: "1px solid var(--border-subtle)",
                      borderRadius: 6,
                      padding: "6px 8px",
                      background: "rgba(8, 13, 18, 0.45)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 6,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
                      <strong>多轨同步试听器（同钟锁相无缝切换）</strong>
                      <span className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
                        {stemWin
                          ? `${fmtSec(stemWin.start_sec)} – ${fmtSec(stemWin.end_sec)} / ${fmtSec(stemWin.total_duration_sec)}`
                          : "点击播放加载 15s 窗口"}
                      </span>
                    </div>
                    {stemWin?.master_peaks && (
                      <canvas
                        ref={stemCanvasRef}
                        style={{ width: "100%", height: 44, borderRadius: 4, cursor: "pointer" }}
                        title="点击波形任意位置跳转试听 15s 多轨窗口"
                        onClick={(e) => {
                          const rect = e.currentTarget.getBoundingClientRect();
                          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
                          loadAndPlayStemsAt(frac * stemWin.total_duration_sec, true);
                        }}
                      />
                    )}
                    <div className="tm-row" style={{ fontSize: 10.5 }}>
                      <button
                        className="cta-cyan"
                        disabled={stemLoading}
                        onClick={() => {
                          if (stemPlaying) {
                            stopStemPlayback();
                          } else {
                            loadAndPlayStemsAt(stemWin?.start_sec ?? 0, true);
                          }
                        }}
                      >
                        {stemLoading ? "解码中..." : stemPlaying ? "停止试听" : "播放多轨"}
                      </button>
                      {autoOutcome.master_mix_path && (
                        <button
                          className={activeStem === "master" ? "cta-amber" : ""}
                          onClick={() => applyStemSoloGain("master")}
                          title={stemWin?.master_lufs != null ? `窗口响度 ${stemWin.master_lufs.toFixed(1)} LUFS` : undefined}
                        >
                          母带 Master{stemWin?.master_lufs != null ? ` (${stemWin.master_lufs.toFixed(1)})` : ""}
                        </button>
                      )}
                      {autoOutcome.converted_vocal_path && (
                        <button
                          className={activeStem === "vocal" ? "cta-amber" : ""}
                          onClick={() => applyStemSoloGain("vocal")}
                          title={stemWin?.vocal_lufs != null ? `窗口响度 ${stemWin.vocal_lufs.toFixed(1)} LUFS` : undefined}
                        >
                          翻唱干声 Vocal{stemWin?.vocal_lufs != null ? ` (${stemWin.vocal_lufs.toFixed(1)})` : ""}
                        </button>
                      )}
                      {autoOutcome.backing_stem_path && (
                        <button
                          className={activeStem === "backing" ? "cta-amber" : ""}
                          onClick={() => applyStemSoloGain("backing")}
                          title={stemWin?.backing_lufs != null ? `窗口响度 ${stemWin.backing_lufs.toFixed(1)} LUFS` : undefined}
                        >
                          原曲伴奏 Backing{stemWin?.backing_lufs != null ? ` (${stemWin.backing_lufs.toFixed(1)})` : ""}
                        </button>
                      )}
                      <label
                        style={{ display: "inline-flex", alignItems: "center", gap: 4, marginLeft: 4 }}
                        title="切换母带/干声/伴奏独奏时自动按 BS.1770-4 对齐响度，消除音量跳变错觉"
                      >
                        <input
                          type="checkbox"
                          checked={stemLufsMatched}
                          onChange={(e) => {
                            const on = e.target.checked;
                            setStemLufsMatched(on);
                            applyStemSoloGain(activeStem, on);
                          }}
                        />
                        响度对齐 (LUFS)
                      </label>
                    </div>
                  </div>
                )}
                {(autoOutcome.master_mix_path || autoOutcome.converted_vocal_path) &&
                  renderMasterExportStrip(
                    autoOutcome.master_mix_path || autoOutcome.converted_vocal_path || "",
                    "veora_cover_master",
                    "Mode 3 · 流媒体响度预设一键母带导出（24-bit WAV / FLAC）",
                    {
                      title: `${autoOutcome.plan.intent.character_query || "Veora"} - ${autoOutcome.plan.intent.song_query || "AI Cover"}`,
                      character_name: autoOutcome.plan.intent.character_query || null,
                      master_path: autoOutcome.master_mix_path,
                      vocal_path: autoOutcome.converted_vocal_path,
                      backing_path: autoOutcome.backing_stem_path,
                      harmony_path: autoOutcome.harmony_stem_path ?? null,
                      backend_used: autoOutcome.backend_used,
                      executed_tier: autoOutcome.executed_tier,
                      mastering_qc: autoOutcome.master_qc ?? null,
                      vocal_qc: autoOutcome.qc_report ?? null,
                      warnings: autoOutcome.warnings,
                    }
                  )}
                {autoOutcome.train_job &&
                  renderTrainTelemetryCard(autoOutcome.train_job, { showAutoPollToggle: false })}
                {autoOutcome.qc_report && (
                  <div className="tm-row" style={{ fontSize: 11, justifyContent: "space-between" }}>
                    <span>
                      自动质检：{autoOutcome.qc_report.health_score.toFixed(1)}/100（检出 {autoOutcome.qc_report.defects.length} 处破音/瑕疵）
                    </span>
                    {autoOutcome.converted_vocal_path && (
                      <button
                        onClick={() => {
                          stopStemPlayback();
                          const vp = autoOutcome.converted_vocal_path ?? "";
                          setVocalPath(vp);
                          if (autoOutcome.backing_stem_path) {
                            setMode1BackingPath(autoOutcome.backing_stem_path);
                            abBuffersRef.current.backing = null;
                            abBuffersRef.current.backingKey = "";
                          }
                          setQcReport(autoOutcome.qc_report);
                          if (vp) {
                            invoke<WaveformPeaks>("get_audio_waveform_peaks", {
                              audioPath: vp,
                              numBins: 480,
                            })
                              .then(setVocalPeaks)
                              .catch(() => undefined);
                            invoke<WaveformPitchOverlay>("get_audio_pitch_overlay", {
                              audioPath: vp,
                              numBins: 480,
                            })
                              .then(setVocalPitchOverlay)
                              .catch(() => undefined);
                          }
                          setTab("qc_patch");
                        }}
                      >
                        送入 Mode 1 局部精修
                      </button>
                    )}
                  </div>
                )}
                {autoOutcome.warnings.length > 0 && (
                  <div className="tm-warning-box">
                    {autoOutcome.warnings.map((w, i) => (
                      <div key={i} style={{ display: "flex", gap: 6 }}>
                        <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 1 }} />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {huntPlan && (
              <div className="tm-card">
                <div className="lab-section-title">
                  <span>
                    角色：{huntPlan.intent.character_query || "未识别"} · 曲目：
                    {huntPlan.intent.song_query || "未指定"}
                    {huntPlan.intent.transpose_hint != null
                      ? ` (${huntPlan.intent.transpose_hint > 0 ? "+" : ""}${huntPlan.intent.transpose_hint}st)`
                      : ""}
                  </span>
                  <span className="tm-badge neon">{HUNT_TIER_LABEL[huntPlan.selected_tier]}</span>
                </div>

                {huntPlan.local_candidates.length > 0 && (
                  <div className="tm-list">
                    {huntPlan.local_candidates.map((c, idx) => (
                      <div key={idx} className="tm-list-item">
                        <div>
                          <strong>{c.character_name}</strong>{" "}
                          <span className="tm-badge">{c.model_tier}</span>
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>
                            {c.model_path}
                          </div>
                        </div>
                        <span className="mono">{(c.match_score * 100).toFixed(0)}%</span>
                      </div>
                    ))}
                  </div>
                )}

                {huntPlan.community_candidates.length > 0 && (
                  <div className="tm-list">
                    {huntPlan.community_candidates.map((c, idx) => (
                      <div key={idx} className="tm-list-item">
                        <div>
                          <strong>{c.repo_id}</strong>{" "}
                          <span className="tm-badge">{c.source}</span>
                          <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>
                            ↓ {c.downloads} · ♥ {c.likes}
                          </div>
                        </div>
                        <button
                          className="cta-cyan"
                          onClick={() => downloadCommunityCandidate(c.repo_id)}
                          disabled={downloadingRepo !== null}
                          style={{ fontSize: 10.5, padding: "3px 8px" }}
                        >
                          {downloadingRepo === c.repo_id ? "下载校验中..." : "下载并入库 L1"}
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5 }}>
                  {huntPlan.execution_steps.map((step, i) => (
                    <div key={i} style={{ color: "var(--ink-primary)" }}>
                      {i + 1}. {step}
                    </div>
                  ))}
                </div>

                {huntPlan.warnings.length > 0 && (
                  <div className="tm-warning-box">
                    {huntPlan.warnings.map((w, i) => (
                      <div key={i} style={{ display: "flex", gap: 6 }}>
                        <AlertTriangle size={12} style={{ flexShrink: 0, marginTop: 1 }} />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="tm-card">
              <div className="lab-section-title">
                <Layers size={13} />
                <span>Mode 3 · 双角色全自动合唱与乐句编排 (Duet Studio)</span>
                <div style={{ marginLeft: "auto", display: "flex", gap: 4 }}>
                  <button
                    className={`mini-btn ${duetInputMode === "auto" ? "active" : ""}`}
                    onClick={() => setDuetInputMode("auto")}
                  >
                    单曲全自动双人
                  </button>
                  <button
                    className={`mini-btn ${duetInputMode === "stems" ? "active" : ""}`}
                    onClick={() => setDuetInputMode("stems")}
                  >
                    已有双人干声
                  </button>
                </div>
              </div>
              <div style={{ fontSize: 11, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                {duetInputMode === "auto"
                  ? "单曲原歌 + 两个角色名一键闭环：自动分离伴奏 → 双角色分别寻声转换与自动移调 → 乐句交替/副歌合唱 → BS.1770-4 合规母带。"
                  : "按乐句呼吸边界与能量自动编排角色 A / B 交替主唱与副歌双声部合唱（等功率交叉淡化 + 立体声声像分离），可选直接叠合伴奏输出 BS.1770-4 合规母带。"}
              </div>
              {duetInputMode === "auto" ? (
                <>
                  <div className="tm-row">
                    <input
                      className="tm-input"
                      value={duetSongPath}
                      onChange={(e) => setDuetSongPath(e.target.value)}
                      placeholder="原曲音频路径 (WAV/FLAC/MP3)"
                    />
                    <input
                      className="tm-input"
                      value={duetOutDir}
                      onChange={(e) => setDuetOutDir(e.target.value)}
                      placeholder="输出目录 (例如 ./outputs/auto_duet)"
                    />
                  </div>
                  <div className="tm-row">
                    <input
                      className="tm-input"
                      value={duetCharA}
                      onChange={(e) => setDuetCharA(e.target.value)}
                      placeholder="角色 A 名称/别名 (如 弦卷心)"
                    />
                    <input
                      className="tm-input"
                      value={duetCharB}
                      onChange={(e) => setDuetCharB(e.target.value)}
                      placeholder="角色 B 名称/别名 (如 初音未来)"
                    />
                  </div>
                </>
              ) : (
                <>
                  <div className="tm-row">
                    <input
                      className="tm-input"
                      value={duetVocalA}
                      onChange={(e) => setDuetVocalA(e.target.value)}
                      placeholder="角色 A 干声路径 (Lead A .wav)"
                    />
                    <input
                      className="tm-input"
                      value={duetVocalB}
                      onChange={(e) => setDuetVocalB(e.target.value)}
                      placeholder="角色 B 干声路径 (Lead B .wav)"
                    />
                  </div>
                  <div className="tm-row">
                    <input
                      className="tm-input"
                      value={duetBacking}
                      onChange={(e) => setDuetBacking(e.target.value)}
                      placeholder="可选伴奏路径 (留空仅输出合唱干声)"
                    />
                    <input
                      className="tm-input"
                      value={duetOutDir}
                      onChange={(e) => setDuetOutDir(e.target.value)}
                      placeholder="输出目录 (例如 ./outputs/duet)"
                    />
                  </div>
                </>
              )}
              <div className="tm-row" style={{ gap: 6 }}>
                <input
                  className="tm-input"
                  value={duetLyricsPath}
                  onChange={(e) => setDuetLyricsPath(e.target.value)}
                  placeholder="可选 .lrc/.srt 歌词路径（支持 [A]/[B]/[合] 按句直指分配角色）"
                />
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={async () => {
                    const picked = await open({
                      multiple: false,
                      filters: [{ name: "Lyrics", extensions: ["lrc", "srt", "txt"] }],
                    });
                    if (typeof picked === "string") setDuetLyricsPath(picked);
                  }}
                >
                  选歌词
                </button>
              </div>
              <div className="tm-row" style={{ gap: 8, flexWrap: "wrap" }}>
                <select
                  className="tm-input"
                  style={{ maxWidth: 190 }}
                  value={duetMode}
                  onChange={(e) => setDuetMode(e.target.value as DuetRoutingMode)}
                >
                  <option value="alternating_phrases">主歌交替 · 副歌合唱</option>
                  <option value="strict_alternate">全程严格交替 (A/B)</option>
                  <option value="chorus_both">A 主唱 · 副歌双人合唱</option>
                </select>
                <label className="mono" style={{ fontSize: 10.5, color: "var(--ink-secondary)", display: "flex", alignItems: "center", gap: 6 }}>
                  声像展宽 {Math.round(duetPanWidth * 100)}%
                  <input
                    type="range"
                    min={0}
                    max={0.8}
                    step={0.05}
                    value={duetPanWidth}
                    onChange={(e) => setDuetPanWidth(parseFloat(e.target.value))}
                  />
                </label>
                <button
                  className="cta-cyan"
                  disabled={
                    duetBusy ||
                    (duetInputMode === "auto"
                      ? !duetSongPath.trim() || !duetCharA.trim() || !duetCharB.trim()
                      : !duetVocalA.trim() || !duetVocalB.trim())
                  }
                  onClick={async () => {
                    setDuetBusy(true);
                    try {
                      if (duetInputMode === "auto") {
                        const req: AutonomousDuetRequest = {
                          song_audio_path: duetSongPath.trim(),
                          character_a: duetCharA.trim(),
                          character_b: duetCharB.trim(),
                          output_dir: duetOutDir.trim() || "./outputs/auto_duet",
                          mode: duetMode,
                          duet_pan_width: duetPanWidth,
                          master_preset: "spotify",
                          master_format: "flac24",
                          allow_online_lookup: allowOnline,
                          lyrics_path: duetLyricsPath.trim() || null,
                        };
                        const res = await invoke<AutonomousDuetOutcome>(
                          "execute_autonomous_duet_cmd",
                          { request: req }
                        );
                        setDuetOutcome({
                          ...res.duet,
                          warnings: res.warnings,
                        });
                        onToast(
                          `全自动双人合唱完成 (${res.character_a} + ${res.character_b})：${res.duet.plan.segments.length} 乐句`
                        );
                      } else {
                        const req: DuetCoverRequest = {
                          vocal_a_path: duetVocalA.trim(),
                          vocal_b_path: duetVocalB.trim(),
                          backing_path: duetBacking.trim() || null,
                          output_dir: duetOutDir.trim() || "./outputs/duet",
                          mode: duetMode,
                          duet_pan_width: duetPanWidth,
                          master_preset: "spotify",
                          master_format: "flac24",
                          lyrics_path: duetLyricsPath.trim() || null,
                        };
                        const res = await invoke<DuetCoverOutcome>("execute_duet_cover_cmd", { request: req });
                        setDuetOutcome(res);
                        onToast(
                          `双人合唱编排完成：${res.plan.segments.length} 乐句 (A ${res.plan.lead_a_sec.toFixed(1)}s / B ${res.plan.lead_b_sec.toFixed(1)}s / 合唱 ${res.plan.both_duet_sec.toFixed(1)}s)`
                        );
                      }
                    } catch (err) {
                      onToast(`双人合唱失败：${String(err)}`);
                    } finally {
                      setDuetBusy(false);
                    }
                  }}
                >
                  {duetBusy ? "双人合唱合成中..." : duetInputMode === "auto" ? "一键全自动双人合唱" : "生成双人合唱"}
                </button>
              </div>
              {duetOutcome && (
                <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 4 }}>
                  <div
                    style={{
                      display: "flex",
                      height: 10,
                      borderRadius: 4,
                      overflow: "hidden",
                      border: "1px solid rgba(148,163,184,0.22)",
                      background: "rgba(15,23,42,0.55)",
                    }}
                  >
                    {duetOutcome.plan.segments.map((seg) => {
                      const widthPct =
                        duetOutcome.plan.total_duration_sec > 0
                          ? ((seg.end_sec - seg.start_sec) / duetOutcome.plan.total_duration_sec) * 100
                          : 0;
                      const bg =
                        seg.role === "lead_a"
                          ? "#38bdf8"
                          : seg.role === "lead_b"
                          ? "#c084fc"
                          : "#facc15";
                      return (
                        <div
                          key={seg.index}
                          title={`#${seg.index + 1} ${seg.start_sec.toFixed(1)}s–${seg.end_sec.toFixed(1)}s · ${seg.role}${seg.lyric_text ? ` · 「${seg.lyric_text}」` : ""}`}
                          style={{ width: `${Math.max(widthPct, 0.5)}%`, background: bg }}
                        />
                      );
                    })}
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
                    A(蓝) {duetOutcome.plan.lead_a_sec.toFixed(1)}s · B(紫){" "}
                    {duetOutcome.plan.lead_b_sec.toFixed(1)}s · 合唱(金){" "}
                    {duetOutcome.plan.both_duet_sec.toFixed(1)}s · 干声健康度{" "}
                    {duetOutcome.vocal_qc.health_score}/100
                  </div>
                </div>
              )}
            </div>

            <div className="tm-card">
              <div className="lab-section-title">
                <span>Mode 3 · 多曲目批量翻唱队列 (Batch Cover Queue)</span>
                <span className="mono">{batchQueueItems.length} 首待执行</span>
              </div>
              <div className="tm-row" style={{ flexWrap: "wrap", gap: 6 }}>
                <input
                  type="text"
                  value={batchQueueCharacter}
                  onChange={(e) => setBatchQueueCharacter(e.target.value)}
                  placeholder="目标角色（如：弦卷心）"
                  style={{ width: 130, padding: "4px 6px", fontSize: 11 }}
                />
                <button onClick={addSongsToBatchQueue} disabled={batchQueueBusy} style={{ fontSize: 11 }}>
                  <Plus size={12} /> 批量添加歌曲
                </button>
                <select
                  value={batchQueuePreset}
                  onChange={(e) => setBatchQueuePreset(e.target.value as LoudnessPreset | "none")}
                  style={{ fontSize: 11, padding: "4px 6px" }}
                >
                  <option value="spotify">Spotify -14 LUFS FLAC24</option>
                  <option value="bilibili">Bilibili -14 LUFS FLAC24</option>
                  <option value="apple_music">Apple Music -16 LUFS FLAC24</option>
                  <option value="club">Club -11 LUFS FLAC24</option>
                  <option value="none">仅输出默认母带 WAV</option>
                </select>
                {batchQueueItems.length > 0 && (
                  <button
                    onClick={() => setBatchQueueItems([])}
                    disabled={batchQueueBusy}
                    style={{ fontSize: 10.5, padding: "3px 7px" }}
                  >
                    清空队列
                  </button>
                )}
              </div>
              {batchQueueItems.length > 0 && (
                <div className="tm-list" style={{ maxHeight: 130 }}>
                  {batchQueueItems.map((it, idx) => (
                    <div key={it.song_audio_path} className="tm-list-item" style={{ fontSize: 11 }}>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div>
                          <span className="mono" style={{ color: "var(--ink-muted)" }}>
                            #{idx + 1}
                          </span>{" "}
                          <strong>{it.prompt}</strong>
                        </div>
                        <div
                          className="mono"
                          style={{
                            fontSize: 10,
                            color: "var(--ink-secondary)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                          title={it.song_audio_path}
                        >
                          {it.song_audio_path}
                        </div>
                      </div>
                      <button
                        onClick={() =>
                          setBatchQueueItems((prev) =>
                            prev.filter((_, i) => i !== idx)
                          )
                        }
                        disabled={batchQueueBusy}
                        style={{ fontSize: 10, padding: "2px 6px", color: "#f87171" }}
                      >
                        移除
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <div className="tm-row" style={{ flexWrap: "wrap", gap: 6 }}>
                <button
                  onClick={async () => {
                    const p = await open({ directory: true, multiple: false });
                    if (typeof p === "string") setBatchQueueOutDir(p);
                  }}
                  disabled={batchQueueBusy}
                  style={{ fontSize: 11 }}
                >
                  {batchQueueOutDir ? "已选输出根目录" : "选择输出目录"}
                </button>
                <button
                  className="cta-amber"
                  onClick={() => runBatchCoverQueue(false)}
                  disabled={batchQueueBusy || batchQueueItems.length === 0}
                  style={{ flex: 1 }}
                >
                  <Sparkles size={12} />{" "}
                  {batchQueueBusy
                    ? batchQueueCancelling
                      ? "正在安全中止队列..."
                      : "批量翻唱队列执行中..."
                    : `启动批量翻唱队列 (${batchQueueItems.length} 首)`}
                </button>
                {batchQueueBusy && (
                  <button
                    onClick={cancelBatchCoverQueue}
                    disabled={batchQueueCancelling}
                    style={{
                      fontSize: 11,
                      padding: "4px 10px",
                      color: "#f87171",
                      borderColor: "rgba(248,113,113,0.45)",
                    }}
                  >
                    {batchQueueCancelling ? "中止信号已发" : "安全中止队列"}
                  </button>
                )}
                {!batchQueueBusy &&
                  batchQueueOutcome &&
                  batchQueueItems.length > 0 &&
                  (batchQueueOutcome.failed_items > 0 || batchQueueOutcome.cancelled) && (
                    <button
                      onClick={() => runBatchCoverQueue(true)}
                      style={{
                        fontSize: 11,
                        padding: "4px 10px",
                        color: "#38bdf8",
                        borderColor: "rgba(56,189,248,0.45)",
                      }}
                    >
                      断点续跑未完成/失败项
                    </button>
                  )}
              </div>
              {batchQueueOutcome && (
                <>
                  <div
                    className="mono"
                    style={{
                      fontSize: 10.5,
                      color: "var(--ink-secondary)",
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <span>
                      成功 {batchQueueOutcome.succeeded_items}/{batchQueueOutcome.total_items}
                    </span>
                    {(batchQueueOutcome.skipped_items ?? 0) > 0 && (
                      <span style={{ color: "#38bdf8" }}>
                        跳过 {batchQueueOutcome.skipped_items}
                      </span>
                    )}
                    {batchQueueOutcome.failed_items > 0 && (
                      <span style={{ color: "#f87171" }}>
                        失败 {batchQueueOutcome.failed_items}
                      </span>
                    )}
                    {batchQueueOutcome.cancelled && (
                      <span className="tm-badge" style={{ color: "#fbbf24" }}>
                        已安全中止
                      </span>
                    )}
                  </div>
                  <div className="tm-list" style={{ maxHeight: 140 }}>
                    {batchQueueOutcome.items.map((r) => (
                      <div key={r.index} className="tm-list-item" style={{ fontSize: 10.5 }}>
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <span
                              className="tm-badge"
                              style={{
                                color: r.skipped
                                  ? "#38bdf8"
                                  : r.succeeded
                                    ? "#7dffb0"
                                    : "#f87171",
                              }}
                            >
                              {r.skipped ? "SKIP" : r.succeeded ? "OK" : "FAIL"}
                            </span>
                            <strong>{r.prompt}</strong>
                            <span className="mono" style={{ color: "var(--ink-muted)" }}>
                              {(r.elapsed_ms / 1000).toFixed(1)}s
                            </span>
                          </div>
                          <div
                            className="mono"
                            style={{
                              fontSize: 10,
                              color: r.succeeded ? "var(--ink-secondary)" : "#f87171",
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                            }}
                          >
                            {r.exported_master_path ?? r.outcome?.master_mix_path ?? r.error ?? ""}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>

            <div className="tm-card">
              <div className="lab-section-title">
                <span>本地角色音模资产库 (CharacterAssetVault)</span>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  {vaultHealth && (
                    <span
                      className={`tm-badge ${vaultHealth.broken_assets === 0 ? "neon" : ""}`}
                      style={{
                        color: vaultHealth.broken_assets === 0 ? "#7dffb0" : "#f87171",
                      }}
                    >
                      健康 {vaultHealth.healthy_assets}/{vaultHealth.total_assets}
                    </span>
                  )}
                  <span className="mono">{vaultAssets.length} 个角色</span>
                  {vaultAssets.length > 0 && (
                    <button
                      onClick={runVaultHealthCheck}
                      disabled={vaultHealthBusy}
                      style={{ fontSize: 10.5, padding: "2px 7px" }}
                    >
                      {vaultHealthBusy ? "校验中..." : "巡检 SHA-256"}
                    </button>
                  )}
                </div>
              </div>
              {vaultAssets.length > 0 ? (
                <div className="tm-list" style={{ maxHeight: 220 }}>
                  {vaultAssets.map((a) => {
                    const h = vaultHealth?.items.find((it) => it.asset_id === a.asset_id);
                    const isEditing = editingAssetId === a.asset_id;
                    return (
                      <div
                        key={a.asset_id}
                        className="tm-list-item"
                        style={{ flexDirection: "column", alignItems: "stretch", gap: 4 }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "flex-start",
                            gap: 6,
                          }}
                        >
                          <div style={{ minWidth: 0, flex: 1 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                              <strong>{a.character_name}</strong>
                              <span className="tm-badge">{a.model_tier}</span>
                              {a.vocal_range && (
                                <span
                                  className="tm-badge mono"
                                  style={{ color: "#fbbf24" }}
                                  title={`中位音高 MIDI ${a.vocal_range.median_midi.toFixed(1)} · Mode 3 自动推荐移调`}
                                >
                                  {a.vocal_range.range_label}
                                </span>
                              )}
                              {h && (
                                <span
                                  className="tm-badge"
                                  style={{
                                    color: h.healthy ? "#7dffb0" : "#f87171",
                                  }}
                                >
                                  {h.healthy ? "健康" : "异常"}
                                </span>
                              )}
                              {a.aliases.length > 0 && (
                                <span style={{ fontSize: 10, color: "var(--ink-muted)" }}>
                                  ({a.aliases.join(" / ")})
                                </span>
                              )}
                            </div>
                            <div
                              className="mono"
                              style={{
                                fontSize: 10,
                                color: "var(--ink-secondary)",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                              title={a.model_path}
                            >
                              {a.model_path}
                            </div>
                            {h && (
                              <div className="mono" style={{ fontSize: 9.5, color: "var(--ink-muted)" }}>
                                {h.model_exists
                                  ? `${(h.model_size_bytes / 1048576).toFixed(2)} MB`
                                  : "文件缺失"}
                                {h.model_sha256 ? ` · sha256:${h.model_sha256.slice(0, 12)}` : ""}
                                {h.index_path
                                  ? ` · index:${h.index_exists ? "OK" : "缺失"}`
                                  : ""}
                              </div>
                            )}
                            {h && h.issues.length > 0 && (
                              <div style={{ fontSize: 10, color: "#f87171", marginTop: 2 }}>
                                {h.issues.join("；")}
                              </div>
                            )}
                          </div>
                          <div style={{ display: "flex", gap: 4, flexShrink: 0, flexWrap: "wrap" }}>
                            <button
                              onClick={() => tagVaultAssetRange(a)}
                              disabled={vaultActionBusy}
                              style={{ fontSize: 10, padding: "2px 6px", color: "#fbbf24" }}
                              title="选择该角色的参考干声，自动分析中位音高与音域范围以辅助 Mode 3 自动推荐移调"
                            >
                              标注音域
                            </button>
                            <button
                              onClick={() => useVaultAssetInMode1(a)}
                              disabled={vaultActionBusy}
                              style={{ fontSize: 10, padding: "2px 6px", color: "#22d3ee" }}
                              title="设为 Mode 1 破音局部神经重绘的目标音色"
                            >
                              设为 M1 音色
                            </button>
                            <button
                              onClick={() =>
                                isEditing ? setEditingAssetId(null) : startEditVaultAsset(a)
                              }
                              disabled={vaultActionBusy}
                              style={{ fontSize: 10, padding: "2px 6px" }}
                            >
                              {isEditing ? "取消" : "编辑"}
                            </button>
                            <button
                              onClick={() => removeVaultAsset(a)}
                              disabled={vaultActionBusy}
                              style={{ fontSize: 10, padding: "2px 6px", color: "#f87171" }}
                              title="仅从资产库清单移除，不会删除硬盘上的本地模型文件"
                            >
                              移除
                            </button>
                          </div>
                        </div>
                        {isEditing && (
                          <div
                            style={{
                              display: "flex",
                              flexDirection: "column",
                              gap: 4,
                              paddingTop: 4,
                              borderTop: "1px dashed var(--border-subtle)",
                            }}
                          >
                            <div className="tm-grid-2">
                              <input
                                type="text"
                                value={editName}
                                onChange={(e) => setEditName(e.target.value)}
                                placeholder="角色名"
                                style={{ padding: "3px 6px", fontSize: 11 }}
                              />
                              <input
                                type="text"
                                value={editAliases}
                                onChange={(e) => setEditAliases(e.target.value)}
                                placeholder="别名（逗号分隔）"
                                style={{ padding: "3px 6px", fontSize: 11 }}
                              />
                            </div>
                            <div className="tm-row">
                              <input
                                type="text"
                                value={editIndexPath}
                                onChange={(e) => setEditIndexPath(e.target.value)}
                                placeholder="可选 FAISS .index 路径（留空清除）"
                                style={{ flex: 1, padding: "3px 6px", fontSize: 11 }}
                              />
                              <button
                                className="cta-cyan"
                                onClick={() => saveEditVaultAsset(a.asset_id)}
                                disabled={vaultActionBusy}
                                style={{ fontSize: 10.5, padding: "2px 8px" }}
                              >
                                保存
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  资产库尚空。登记本地 `.pth` / `.safetensors` / `.vvoice` 后，L1 寻声可毫秒级复用。
                </div>
              )}

              <div className="tm-grid-2">
                <input
                  type="text"
                  placeholder="角色名（如：弦卷心）"
                  value={regName}
                  onChange={(e) => setRegName(e.target.value)}
                  style={{ padding: "4px 6px" }}
                />
                <input
                  type="text"
                  placeholder="别名（逗号分隔，如 Kokoro, 心心）"
                  value={regAliases}
                  onChange={(e) => setRegAliases(e.target.value)}
                  style={{ padding: "4px 6px" }}
                />
              </div>
              <div className="tm-row">
                <select
                  value={regTier}
                  onChange={(e) => setRegTier(e.target.value as ModelTier)}
                  style={{ padding: "4px 6px" }}
                >
                  <option value="studio_rvc_v2">Studio RVC v2 (.pth)</option>
                  <option value="safetensors">Safetensors</option>
                  <option value="preview_vvoice">Preview .vvoice</option>
                </select>
                <input
                  type="text"
                  placeholder="模型路径"
                  value={regModelPath}
                  onChange={(e) => setRegModelPath(e.target.value)}
                  style={{ flex: 1, padding: "4px 6px" }}
                />
                <button
                  onClick={async () => {
                    const p = await open({
                      multiple: false,
                      filters: [{ name: "Voice Model", extensions: ["pth", "safetensors", "vvoice"] }],
                    });
                    if (typeof p === "string") setRegModelPath(p);
                  }}
                >
                  浏览
                </button>
                <button className="cta-cyan" onClick={registerVaultAsset}>
                  入库
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </aside>
  );
}
