export interface DisposableLike {
  dispose?: () => void;
}

export interface KvCacheEntry<TKv = unknown> {
  readonly key: string;
  readonly pastKeyValues: TKv;
  readonly seqLength: number;
  readonly createdAt: number;
}

/**
 * Collects every disposable tensor/object reference inside a nested KV-cache structure.
 */
function collectDisposables(value: unknown, out: Set<DisposableLike>, visited: Set<unknown>): void {
  if (
    !value ||
    typeof value !== 'object' ||
    ArrayBuffer.isView(value) ||
    value instanceof ArrayBuffer ||
    visited.has(value)
  ) {
    return;
  }
  visited.add(value);

  const candidate = value as DisposableLike;
  if (typeof candidate.dispose === 'function') {
    out.add(candidate);
    // Stop recursion on leaf Tensor objects (identified by `'dims' in value` WITHOUT invoking
    // the `.data` getter, which throws on GPU-resident WebGPU tensors and would walk millions of floats).
    // Container objects with `.dispose()` (like DynamicCache) have no `dims` and still recurse.
    if ('dims' in value) {
      return;
    }
  }

  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      collectDisposables(value[i], out, visited);
    }
    return;
  }

  if (value instanceof Map) {
    for (const v of value.values()) {
      collectDisposables(v, out, visited);
    }
    return;
  }

  const record = value as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    collectDisposables(record[key], out, visited);
  }
}

/**
 * Disposes every GPU/ONNX tensor inside `target`, excluding any tensor present in `preserve`.
 * Crucial for WebGPU so temporary per-question outputs never leak VRAM while keeping shared stateKV intact.
 */
export function disposeTensors(target: unknown, preserve?: unknown): number {
  const toDispose = new Set<DisposableLike>();
  const protectedRefs = new Set<DisposableLike>();

  if (preserve !== undefined) {
    collectDisposables(preserve, protectedRefs, new Set());
  }
  collectDisposables(target, toDispose, new Set());

  let disposedCount = 0;
  for (const item of toDispose) {
    if (!protectedRefs.has(item)) {
      try {
        item.dispose?.();
        disposedCount++;
      } catch {
        // Ignore already-disposed WebGPU buffers
      }
    }
  }
  return disposedCount;
}

/**
 * Bounded LRU cache for GPU-resident state KV-Caches.
 * Automatically disposes evicted GPU tensors to guarantee bounded VRAM usage.
 */
export class LruKvCache<TKv = unknown> {
  private readonly maxEntries: number;
  private readonly map = new Map<string, KvCacheEntry<TKv>>();

  constructor(maxEntries = 4) {
    this.maxEntries = Math.max(0, maxEntries);
  }

  get size(): number {
    return this.map.size;
  }

  get(key: string): KvCacheEntry<TKv> | undefined {
    const entry = this.map.get(key);
    if (!entry) return undefined;
    // Refresh recency
    this.map.delete(key);
    this.map.set(key, entry);
    return entry;
  }

  set(key: string, pastKeyValues: TKv, seqLength: number): KvCacheEntry<TKv> {
    const entry: KvCacheEntry<TKv> = {
      key,
      pastKeyValues,
      seqLength,
      createdAt: Date.now(),
    };

    if (this.maxEntries === 0) {
      return entry;
    }

    const existing = this.map.get(key);
    if (existing) {
      this.map.delete(key);
      disposeTensors(existing.pastKeyValues, pastKeyValues);
    }

    this.map.set(key, entry);

    while (this.map.size > this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.map.get(oldestKey);
      this.map.delete(oldestKey);
      if (oldest) {
        disposeTensors(oldest.pastKeyValues, pastKeyValues);
      }
    }

    return entry;
  }

  clear(): void {
    for (const entry of this.map.values()) {
      disposeTensors(entry.pastKeyValues);
    }
    this.map.clear();
  }
}
