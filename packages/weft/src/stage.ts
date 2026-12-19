// Shared-GPU external stage contract: lets one weft host render another weft app directly into a GPUTextureView on the
// same GPUDevice (zero CPU copy, zero compositor copy), drive its clock manually, put it to zero-cost sleep when
// hidden, and receive readiness & ambient palette telemetry back.

export interface StagePalette {
  /** dominant primary colour in linear RGB (0..1+) */
  primary: [number, number, number];
  /** secondary horizon / accent colour in linear RGB */
  secondary: [number, number, number];
  /** ambient fill / shadow colour in linear RGB */
  ambient: [number, number, number];
  /** approximate average scene luminance (0..1+) */
  luminance: number;
}

export interface StageTelemetry {
  /** true once streamed geometry, textures and required pipelines for the current view have settled */
  ready: boolean;
  /** true while a teleport or transition is still streaming in */
  settling?: boolean;
  /** live palette sampled from the active scene so surrounding visuals can harmonise */
  palette?: StagePalette;
  /** human-readable name of the current destination or scene */
  label?: string;
  /** optional extra status fields specific to the hosted stage */
  meta?: Record<string, unknown>;
}

export interface StageDriver {
  /** advance and render one frame into the host's outputView */
  step(dt: number, now?: number): void;
  /** suspend all per-frame stepping and drawing (0 GPU cost while hidden) */
  sleep(): void;
  /** resume stepping when visible again */
  wake(): void;
  /** invoke a stage command (goto, camera, env, catalog, …) */
  command(method: string, params?: Record<string, unknown>): Promise<unknown>;
  /** whether the current view is settled and ready to fade in */
  ready(): boolean;
  /** release GPU resources held by the embedded stage */
  dispose?(): void;
}

export interface StageHost {
  adapter: GPUAdapter;
  device: GPUDevice;
  /** pixel format of the texture returned by view() (e.g. 'rgba16float' or preferred canvas format) */
  format: GPUTextureFormat;
  /** target texture view owned by the host; resized on demand */
  view(width: number, height: number): GPUTextureView;
  /** called by the embedded app once its StageDriver is wired */
  connect(driver: StageDriver): void;
  /** called once initial stage boot completes */
  onReady?(info?: Record<string, unknown>): void;
  /** pushed whenever readiness, destination or ambient palette updates */
  onTelemetry?(data: StageTelemetry): void;
  /** optional hook if the embedded app requests exit */
  onLeave?(): void;
}

export type StageWindow = Window & { stageHost?: StageHost };
