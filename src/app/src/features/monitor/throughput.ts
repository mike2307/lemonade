import type { LoadedModel, SlotData, StatsData } from '../../api';

/** llama.cpp has shipped flat, object, and array-shaped next_token fields. */
export function decodedTokensInSlot(slot: SlotData): number {
  const next = Array.isArray(slot.next_token) ? slot.next_token[0] : slot.next_token;
  const decoded = slot.n_decoded ?? next?.n_decoded;
  return typeof decoded === 'number' && Number.isFinite(decoded)
    ? Math.max(0, decoded)
    : 0;
}

/** Gufo exposes the current request identity as id_task/task_id. */
export function slotRequestId(slot: SlotData): number | null {
  for (const id of [slot.id_task, slot.task_id]) {
    if (typeof id === 'number' && Number.isFinite(id)) return id;
  }
  return null;
}

/**
 * Current llama.cpp omits the cache fields; there n_prompt_tokens is the slot's
 * live context, growing with generated tokens and retained while idle.
 */
export function getCacheTokenCount(slot: SlotData): number {
  if (typeof slot.n_cache_tokens === 'number') return slot.n_cache_tokens;
  if (typeof slot.cache_tokens === 'number') return slot.cache_tokens;
  if (Array.isArray(slot.cache_tokens)) return slot.cache_tokens.length;
  return slot.n_prompt_tokens || 0;
}

const SLOT_CAPABLE_RECIPES = new Set(['llamacpp', 'vllm', 'strata', 'gufo']);

export function isSlotCapableModel(model: { recipe?: string } | null | undefined): boolean {
  return typeof model?.recipe === 'string' && SLOT_CAPABLE_RECIPES.has(model.recipe);
}

/** Select the same slot-capable backend that Router::get_slots() prefers. */
export function mostRecentSlotCapableModel(models: readonly LoadedModel[]): LoadedModel | undefined {
  const candidates = models.filter(model => isSlotCapableModel(model));
  const standard = candidates.filter(model => model.residency_class !== 'routing_helper');
  const pool = standard.length > 0 ? standard : candidates;
  return pool.reduce<LoadedModel | undefined>((latest, model) => {
    if (!latest || (model.last_use ?? 0) > (latest.last_use ?? 0)) return model;
    return latest;
  }, undefined);
}

/** Large context windows put real usage below 0.5%, which must not read as empty. */
export function percentDigits(value: number): string {
  return value > 0 && value < 1 ? '<1' : `${Math.round(value)}`;
}

/** Respect explicit slot activity; old windowed deltas must not keep an idle slot alive. */
export function isSlotProcessing(slot: SlotData, measuredTps = 0): boolean {
  if (typeof slot.is_processing === 'boolean') return slot.is_processing;
  if (slot.state === 'processing') return true;
  if (slot.state === 'idle') return false;
  return measuredTps > 0.05;
}

/** Display the actual two-second sample, not an artificial 200ms ramp. */
export function sampledSlotTps(target: number, active: boolean): number {
  return active && Number.isFinite(target) && target >= 0.05 ? target : 0;
}

function positiveNumber(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0;
}

/**
 * Prefer backend-owned slot timing. Gufo exposes prefill work as flat
 * `n_prompt_tokens_processed` and `prompt_ms`; its `prompt_ms` is native
 * prefill duration, not streamed TTFT, so queueing and model-loading delays
 * cannot inflate this rate.
 */
export function slotPromptTps(slot: SlotData): number {
  const reported = slot.timings?.prompt_per_second;
  if (typeof reported === 'number' && Number.isFinite(reported) && reported > 0) return reported;
  const processed = positiveNumber(slot.n_prompt_tokens_processed);
  const promptMs = positiveNumber(slot.prompt_ms);
  return processed > 0 && promptMs > 0 ? processed * 1000 / promptMs : 0;
}

export interface TokenCounterBaseline {
  output: number;
  prompt: number;
  requests: number | null;
}

export interface SessionTokenDelta {
  baseline: TokenCounterBaseline;
  generated: number;
  processed: number;
}

function total(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

/**
 * Convert server-lifetime token totals into totals for this Monitor session.
 * The first valid snapshot is only a baseline; later snapshots are deltas from
 * that baseline. A reset of the server counters starts a new baseline. The
 * processed value is the cumulative prompt count, including cached tokens.
 */
export function sessionTokenDelta(
  stats: StatsData,
  baseline: TokenCounterBaseline | null,
): SessionTokenDelta | null {
  const output = total(stats.output_tokens_total);
  const prompt = total(stats.prompt_tokens_total);
  if (output === null || prompt === null) return null;

  const requests = total(stats.request_count_total);
  const current: TokenCounterBaseline = { output, prompt, requests };
  if (!baseline || output < baseline.output || prompt < baseline.prompt ||
      (requests !== null && baseline.requests !== null && requests < baseline.requests)) {
    return { baseline: current, generated: 0, processed: 0 };
  }

  return {
    baseline,
    generated: output - baseline.output,
    processed: prompt - baseline.prompt,
  };
}

/**
 * Prefer exact slot counter deltas. They may be unavailable when a request
 * finishes between 2-second polls, so use server live telemetry in that case.
 * A completed request's authoritative TPS is sampled once; old /stats data
 * must not turn into a permanent, fake live reading.
 */
export function selectGenerationTps(
  slotTps: number,
  stats: StatsData | null,
  newCompletion: boolean,
  supportsSlots: boolean,
): number {
  const fromLive = positiveNumber(stats?.live?.estimated_tokens_per_second);
  if (!supportsSlots) {
    // Backends like FastFlowLM have no slots. Preserve the live server metric.
    if (fromLive > 0) return fromLive;
  } else {
    const fromSlots = positiveNumber(slotTps);
    if (fromSlots > 0.05) return fromSlots;
    if ((stats?.live?.active_requests ?? 0) > 0 && fromLive > 0) return fromLive;
  }

  return newCompletion && (stats?.output_tokens ?? 0) > 0
    ? positiveNumber(stats?.tokens_per_second)
    : 0;
}
