# Template Caching Logic (Existing vs Updated)

This document explains template caching in the project in a step-by-step way.

## 0) Complete high-level flow (quick understanding)

```text
Service starts
   |
   v
Read TEMPLATE_CACHE_TTL from config/.env
   |
   v
Incoming request needs template data
   |
   v
Load template list (document types)
   |
   +--> If cached and within TTL -> use cache
   |
   +--> If not cached/expired -> call metadata API, then cache result
   |
   v
Request needs keys for selected document type
   |
   +--> If keys cache (indices_<doc_type>) is valid -> use cache
   |
   +--> If keys cache is expired/missing -> fetch from metadata API, recache
   |
   v
Return template + keys to endpoint/consumer
   |
   v
Subsequent requests within TTL reuse cache (faster, fewer API calls)
   |
   v
After TTL expires, next request refreshes from metadata API automatically
   |
   v
Only if explicit hard refresh is called:
reload_templates() clears cache immediately and forces fresh load
```

In simple words:

1. **Normal mode** uses TTL-based cache to reduce repeated API calls.
2. **Expiry mode** auto-refreshes only when TTL is over.
3. **Force mode** (`reload_templates`) bypasses normal waiting and refreshes now.

## 1) What is being cached

The template system caches two main things:

1. Document types list (from metadata API)
2. Document-type indices/keys (fields for each document type)

Primary implementation location:

- `services/template/template_manager.py`

Configuration source:

- `config/settings.py`
- `.env` (`TEMPLATE_CACHE_TTL`)

---

## 2) Existing caching architecture (still present)

### Step 1: Read cache TTL from environment

- `TEMPLATE_CACHE_TTL` is loaded from environment/config.
- TTL value is in seconds.

### Step 2: TemplateManager maintains cache maps

Inside `TemplateManager`:

- `_cache` stores cached API data (document types + indices)
- `_cache_timestamps` stores when each cache key was written
- `_cache_ttl` stores effective TTL

### Step 3: Cache validation

When reading any cache key:

- `_is_cache_valid(cache_key)` checks:
  - key exists in `_cache`
  - `(current_time - timestamp) < _cache_ttl`

If valid, cached data is used.  
If expired, data is treated as stale and fresh API fetch is required.

### Step 4: Document types load path

`load_templates(auth_token)`:

1. Tries cache key: `document_types`
2. If valid -> reuse cached document types
3. If missing/expired -> fetch from metadata API
4. Save to `_cache["document_types"]` with current timestamp
5. Build/update normalized template map and doc type ID map

### Step 5: Template keys load path

`get_template_keys(document_type, auth_token)`:

1. Normalize document type
2. Build cache key `indices_<normalized_type>`
3. Try cache first
4. If valid -> build normalized keys and return
5. If missing/expired -> fetch indices from metadata API
6. Cache fetched indices and return normalized keys

---

## 3) What was updated recently (new logic)

## Update A: TTL is now authoritative for key freshness

### Before update

- If `template["keys"]` already existed in memory, code could return that directly.
- This could bypass TTL checks and keep stale keys longer than intended.

### After update

- `get_template_keys()` checks cache (`indices_<doc_type>`) first.
- If cache is expired/missing, stale `template["keys"]` is cleared.
- Fresh keys are fetched and recached.

Result: key freshness now follows `TEMPLATE_CACHE_TTL` consistently.

---

## Update B: Reduced forced cache invalidation in hot paths

### Before update

- Some endpoint/batch paths used `reload_templates()` frequently.
- `reload_templates()` clears cache first, reducing TTL benefit.

### After update

- Hot paths now use `load_templates(...)` instead of unconditional hard reload.
- Hard reload remains available for explicit/manual force-refresh scenarios.

Result: cache can actually be reused within TTL windows.

---

## Update C: Template list iteration conflict fixed

### Before update

- `/templates` list flow iterated `TEMPLATES` while other operations could resync/mutate it.
- This could create unstable iteration behavior.

### After update

- Listing flow snapshots templates first (`list(TEMPLATES.items())`) and iterates snapshot.

Result: stable listing loop, no in-loop mutation conflict from resync.

---

## Update D: Safer TTL parsing in config

### Before update

- `int(os.getenv(...))` could fail on invalid value and crash startup.

### After update

- TTL parser validates input and falls back safely to default (`3600`) for:
  - invalid string
  - empty/non-numeric
  - non-positive values
- warning logs are emitted for invalid values.

Result: safer startup and predictable TTL behavior.

---

## 4) End-to-end current flow (step-by-step)

1. App starts and reads `TEMPLATE_CACHE_TTL` from config.
2. First template request calls `load_templates(auth_token)`:
   - checks `document_types` cache
   - fetches API only if cache is missing/expired
3. When keys are needed for a doc type:
   - `get_template_keys()` checks `indices_<doc_type>` cache first
   - if valid -> uses cached indices
   - if expired -> clears stale in-memory keys, fetches fresh indices, recaches
4. `/templates` listing uses a stable snapshot while enriching keys.
5. Cache remains reusable until TTL expires or explicit hard reload is invoked.

---

## 5) How to test quickly

Use short TTL for quick verification:

```env
TEMPLATE_CACHE_TTL=60
```

Then:

1. Restart service.
2. Call `/templates` (or any template-key path) once.
3. Call again within 60s -> should use cache.
4. Wait >60s and call again -> should refresh from source.
5. Restore desired production value (for example `3600`).

---

## 6) Practical notes

- `load_templates()` = TTL-respecting load path (preferred for normal traffic).
- `reload_templates()` = force refresh path (clears cache first).
- If template metadata API is unavailable, some flows may keep previous in-memory template data; integration monitoring is still recommended.

---

## 7) Textual flow diagrams (caching mechanism)

### A) Normal runtime flow (TTL-respecting path)

```text
[Request enters endpoint/service]
            |
            v
 [Need template list?] ---- yes ----> load_templates(auth_token)
            |                               |
            |                               v
            |                    check cache: "document_types"
            |                               |
            |                  +------------+-------------+
            |                  |                          |
            |                HIT                        MISS/EXPIRED
            |                  |                          |
            |                  v                          v
            |         use cached doc types      call metadata API (doc types)
            |                  |                          |
            |                  +------------+-------------+
            |                               |
            |                               v
            |                 rebuild templates + doc_type_id map
            |
            v
 [Need keys for a document_type?] ---- yes ----> get_template_keys(doc_type, auth_token)
                                                |
                                                v
                                    build cache key: "indices_<doc_type>"
                                                |
                                    check cache + TTL for this key
                                                |
                           +--------------------+--------------------+
                           |                                         |
                         HIT                                      MISS/EXPIRED
                           |                                         |
                           v                                         v
                 build normalized keys                      clear stale template["keys"]
                 from cached indices                        fetch indices from metadata API
                           |                                         |
                           |                                         v
                           |                               cache indices + timestamp
                           +--------------------+--------------------+
                                                |
                                                v
                                 return keys to caller/endpoint
```

### B) Force refresh flow (manual/admin hard refresh path)

```text
reload_templates(auth_token)
        |
        v
 clear _cache + _cache_timestamps
        |
        v
 call _load_templates_impl(auth_token)
        |
        v
 fetch document types from metadata API
        |
        v
 rebuild templates + doc_type_id map
        |
        v
 return refreshed template state
```

### C) `/templates` listing stabilization flow

```text
list_templates endpoint
        |
        v
 _sync_list_templates(auth_token)
        |
        v
 load_templates(auth_token=...)   (TTL-aware)
        |
        v
 if TEMPLATES empty -> return empty response
        |
        v
 snapshot = list(TEMPLATES.items())   <-- important fix
        |
        v
 iterate snapshot and call get_template_keys(...) per doc type
        |
        v
 build final response (stable iteration, no in-loop mutation conflict)
```
