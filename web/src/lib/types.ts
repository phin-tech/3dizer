export type PipelineStageKey = 'prep' | 'gen' | 'retopo' | 'rig' | 'pack';
export type StageStatus = 'pending' | 'queued' | 'running' | 'completed' | 'skipped' | 'failed';
export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface ColabState {
  gpu: string;
  session_name: string;
  transport: string;
  active: boolean;
}

export interface ModalState {
  app_name: string;
  gpu: string;
  configured: boolean;
}

export interface RunPodState {
  endpoint_id: string;
  configured: boolean;
}

export interface PresetInfo {
  name: string;
  backend: string;
  faces: number;
  tex_size: number;
  topology?: string;
}

export interface SystemOptions {
  backends: string[];
  computes: string[];
  colab_gpus: string[];
  modal_gpus?: string[];
  rigs: string[];
  riggers: string[];
  collisions: string[];
  topologies: string[];
}

export interface SystemInfo {
  ok: boolean;
  hostname: string;
  lan_urls: string[];
  data_dir: string;
  blender_ok: boolean;
  uv_ok: boolean;
  colab_cli_ok: boolean;
  modal_ok?: boolean;
  modal?: ModalState;
  runpod_ok?: boolean;
  runpod?: RunPodState;
  cuda_host: { ssh: string; vram_gb: number } | string | null;
  colab: ColabState;
  presets: PresetInfo[];
  options: SystemOptions;
}

export interface JobParams {
  preset?: string;
  backend?: string;
  painter?: string | null;
  compute?: string;
  colab_gpu?: string;
  modal_gpu?: string;
  rig_compute?: string;
  faces?: number;
  tex_size?: number;
  topology?: string;
  rig?: string;
  rigger?: string;
  fingers?: boolean;
  test_anim?: boolean;
  height?: number;
  collision?: string;
  [key: string]: unknown;
}

export interface StageState {
  status: StageStatus;
  started_at?: string | null;
  finished_at?: string | null;
  duration_s?: number | null;
  compute?: string | null;
  command?: string[] | null;
  artifacts?: Record<string, string>;
  error?: string | null;
}

export interface JobDimensions {
  width_x: number;
  height_y: number;
  depth_z: number;
}

export interface JobReport {
  asset_name?: string;
  godot_ready?: boolean;
  collision_mode?: string;
  collision_node?: string | null;
  triangles?: number;
  faces?: number;
  quad_ratio?: number;
  vertices?: number;
  target_faces?: number;
  material_count?: number;
  embedded_image_count?: number;
  gltf_material_count?: number;
  gltf_texture_count?: number;
  orm_shared?: boolean;
  dimensions_m?: JobDimensions;
  floor_offset_y?: number;
  non_manifold_edges?: number;
  degenerate_faces?: number;
  has_skeleton?: boolean;
  bone_count?: number;
  root_bone_count?: number;
  max_influences_per_vertex?: number;
  unweighted_vertices?: number;
  unnormalized_vertices?: number;
  godot_humanoid_mapped_bones?: number;
  animations?: string[];
  loop_animations?: string[];
  gltf_animations?: string[];
  gltf_collision_nodes?: string[];
  warnings?: string[];
  errors?: string[];
}

export interface PixelFrameRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PixelClipInfo {
  name: string;
  clip: string;
  direction: string;
  yaw_deg?: number;
  loop: boolean;
  fps: number;
  row?: number;
  frames: PixelFrameRect[];
}

export interface PixelMeta {
  asset_name: string;
  cell_w: number;
  cell_h: number;
  cols: number;
  rows: number;
  atlas_w: number;
  atlas_h: number;
  view: string;
  pitch_deg: number;
  dirs_count: number;
  directions: string[];
  fps: number;
  palette: string;
  outline: string;
  dither: string;
  pivot_px: [number, number];
  ortho_scale: number;
  default_animation: string;
  clips: PixelClipInfo[];
}

export interface PixelRenderParams {
  size: number;
  view: string;
  pitch: number;
  dirs: number;
  palette: string;
  outline: string;
  dither: string;
  anims: string[];
  fps: number;
}

export interface PixelExportResponse {
  ok: boolean;
  dest_dir: string;
  files?: string[];
}

export interface JobUrls {
  input?: string | null;
  rgba?: string | null;
  shape_glb?: string | null;
  high_glb?: string | null;
  low_glb?: string | null;
  rigged_glb?: string | null;
  final_glb?: string | null;
  download_glb?: string | null;
  preview?: string | null;
  report?: string | null;
  landmarks?: string | null;
  pixel_diffuse?: string | null;
  pixel_normal?: string | null;
  pixel_specular?: string | null;
  pixel_tres?: string | null;
  pixel_tscn?: string | null;
  pixel_meta?: string | null;
  pixel_bundle?: string | null;
}

export interface JobSummary {
  run_id: string;
  asset_name: string;
  status: JobStatus;
  queue_state?: JobStatus;
  created_at?: string;
  updated_at?: string;
  current_stage?: PipelineStageKey | null;
  duration_s?: number | null;
  queue_position?: number | null;
  error?: string | null;
  params: JobParams;
  compute?: Record<string, string>;
  stages: Partial<Record<PipelineStageKey, StageState>>;
  report?: JobReport | null;
  pixel?: PixelMeta | null;
  urls: JobUrls;
}

export interface BoneLandmark {
  head: [number, number, number];
  tail: [number, number, number];
}

export interface LandmarksPayload {
  meta?: Record<string, unknown>;
  bones: Record<string, BoneLandmark>;
}

export interface JobDetail extends JobSummary {
  landmarks: LandmarksPayload | null;
  logs: string[];
}

export interface JobsListResponse {
  jobs: JobSummary[];
  queue_depth: number;
  active_run_id: string | null;
}

export interface JobLogEvent {
  run_id: string;
  stage?: string;
  line: string;
}

export interface ColabStatusEvent {
  active: boolean;
  gpu: string;
  session_name: string;
}

export interface ExportResponse {
  ok: boolean;
  dest_path: string;
  bytes?: number;
}

export type ViewportVariant =
  | 'final_glb'
  | 'rigged_glb'
  | 'low_glb'
  | 'high_glb'
  | 'preview'
  | 'rgba'
  | 'pixel_2d';

export type ShadingMode = 'pbr' | 'basecolor' | 'normal' | 'ao' | 'roughness' | 'metallic' | 'clay';

export interface ComposerFile {
  id: string;
  file: File;
  previewUrl: string;
  assetName: string;
}
