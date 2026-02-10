# Challenge: Optimizing Prediction Latency

## 🚩 The Challenge

The `/api/matches` endpoint, which serves the application's homepage and date-specific fixtures, suffered from severe latency.

- **Latency**: 3 to 5 minutes per request.
- **Cause**: The endpoint processed predictions sequentially. For every match found (up to 50 per day), the system had to:
  1.  Read league schedule CSVs from disk.
  2.  Fetch market odds from an external API.
  3.  Run 5+ complex Machine Learning models (BTTS, Goals, Corners, Match Outcome, Score Matrix).
  4.  Calculate value edges.
- **Impact**: High abandonment rates and poor user experience on a "Free Tier" hosting environment (Render) where timeouts are strict.

## 🚀 The Solution: Parallelization & On-Demand Caching

I implemented a two-pillar solution to bring latency down by **over 90%**.

### 1. Parallel Threading (`ThreadPoolExecutor`)

Instead of a single-lane processing loop, the system now uses a pool of worker threads.

- **How it works**: All 50 matches are submitted to a `ThreadPoolExecutor` simultaneously.
- **Result**: The bottleneck shifted from `(Time per Match * N)` to `(Time per Match + Threading Overhead)`.
- **Performance**: Cold starts dropped from ~300s to ~30s.

### 2. On-Demand JSON Caching

To achieve "instant" load times for subsequent visitors.

- **How it works**: The system checks for a date-specific cache file (e.g., `matches_2024-05-12.json`).
- **Hydration**: If the file is missing, the parallel engine calculates it once and "hydrates" the cache.
- **Result**: Subsequent loads for that date take **< 1 second**.

## 🧠 Why this approach?

We chose this "Hybrid" strategy specifically to fit the constraints of **Render's Free Tier**:

1.  **Cost Efficiency**: Standard background worker services (like Celery/Redis) cost money. This approach runs inside the existing web process for free.
2.  **Resource Balance**: We limited the thread pool to `max_workers=10`. This is high enough to parallelize effectively but low enough to avoid triggering CPU usage limits or "Out of Memory" (OOM) errors on a free-tier instance.
3.  **Persistence**: By using disk-based JSON files instead of RAM for caching, the data survives until the instance is spun down, providing high performance for active users without requiring a paid database.

---

**Status**: Successfully verified and deployed.
**Cold Start**: ~31 seconds | **Cached**: < 1 second
