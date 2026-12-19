// weft — a thin WebGPU kit: passes over named resources, WGSL as the single definition.
export { createKit, Kit, View, AutoResolution, WebGPUUnavailable, FLOOR_FEATURES, FLOOR_LIMITS, gpuCaps, type KitOptions, type GpuCaps, type HdrState, type FrameTime, type RunEntry, type WebGPUUnavailableReason } from './kit';
export { defineShader, sourceLine, type Shader, type StructDef, type Vec2, type Vec3, type Vec4, type Mat3, type Mat4 } from './shader';
export { StructView, StructArray, type DeepPartial } from './struct';
export { UniformBuffer, StorageBuffer, Texture, TexView, PingPong, Ref, RunAction, compressedBlock, bytesPerPixel, type TextureDesc, type StorageOptions, type StorageGeometryOptions } from './resources';
export { Compute, ComputeBatch, RenderPass, Draw, DrawBundle, RawItem, type ComputeOptions, type ComputeBatchOptions, type RenderPassOptions, type DrawOptions, type DrawBundleOptions, type DrawTags, type DepthLayer, type BlendMode, type RunItem,
  type PassItem, type DrawEncoder, type Compiler, type PipelineRecord, type AnyPipelineRecord, type SharedPipeline, type Waitable } from './passes';
export { FrameGraph, type GraphEntryOptions } from './graph';
export { BindError, SharedGroup, type Bindable, type SamplerName } from './binder';
export { Camera, type CameraSnapshot } from './camera';
export { Input, PAD, type Device } from './input';
export * from './math';
export { Painter, Atlas, atlasOf, hex, withAlpha, scaleColor, type Color, type Sprite, type PainterOptions } from './painter';
export { MipChain } from './mipgen';
export { HiZ, type HiZOptions } from './hiz';
export { MeshBuilder, TriangleSoup, packColor, packTag, triangulate, VERTEX_BYTES, findCoplanar, separateCoplanar, type GpuMesh, type MeshDataOptions, type CoplanarOptions, type CoplanarPair, type CoplanarStats } from './mesh';
export { blueNoise, blueNoiseTexture } from './bluenoise';
export { Assets, Pack, fetchKept, isLasting, setAssetCache, getAssetCache, inflate, decodeH16, unpackH16, packH16, type AssetsOptions, type PackIndex, type TileIndex } from './assets';
export { loadImageTexture, loadImageArray, loadBitmap, bitmapOf, textureFromBitmaps, generateMips, generateMipsBatch, warmMips, solidTexture, type ImageTextureOptions } from './images';
export { KTX2_MAGIC, parseKtx2, encodeKtx2, textureFromKtx2, loadKtx2Texture, loadCompressedOrImageTexture, supportsTextureFormat, type Ktx2Image, type Ktx2Level, type Ktx2TextureOptions } from './ktx2';
export { gpuName, isAppleGpu, LoadGuard, type LoadGuardKeys } from './device';
export { FrameBudget, type FrameBudgetOptions } from './budget';
export { Taau, type TaauOptions, taauSplatBytes, taauForwardSplat, TAAU_SPLAT_MAX_BYTES } from './taau';
export { type StageHost, type StageDriver, type StageTelemetry, type StagePalette, type StageWindow } from './stage';
