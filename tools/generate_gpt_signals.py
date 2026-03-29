#!/usr/bin/env python3
"""
Standalone script to pre-generate GPT/LLM signal predictions from OctoBot backtesting
SQLite data. Produces a JSON cache file that the GPTEvaluator can use during backtesting
instead of calling the API live.

Usage:
    python tools/generate_gpt_signals.py \
        --data-file /data/octobot/backtesting/ExchangeName_BTCUSDT.data \
        --model gpt-4o-mini \
        --api-key sk-... \
        --symbol BTC/USDT \
        --exchange binance \
        --timeframes 1h 4h \
        --period 20 \
        --output gpt_signals_cache.json
"""
import argparse
import asyncio
import json
import math
import os
import re
import sqlite3
import sys
import time


PREPROMPT = "Predict: {up or down} {confidence%} (no other information)"
DEFAULT_PERIOD = 20
DEFAULT_CONCURRENCY = 2
DEFAULT_MAX_CONFIDENCE_THRESHOLD = 60


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate GPT signal predictions from OctoBot backtesting SQLite data"
    )
    parser.add_argument("--data-file", required=True, help="Path to OctoBot backtesting .data SQLite file")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name (default: gpt-4o-mini)")
    parser.add_argument("--api-key", default=None, help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--base-url", default=None,
                        help="Base URL for API (use for Ollama, e.g. http://localhost:11434/v1)")
    parser.add_argument("--symbol", required=True, help="Trading symbol, e.g. BTC/USDT")
    parser.add_argument("--exchange", required=True, help="Exchange name, e.g. binance")
    parser.add_argument("--timeframes", nargs="+", required=True, help="Timeframes to process, e.g. 1h 4h 1d")
    parser.add_argument("--period", type=int, default=DEFAULT_PERIOD,
                        help=f"Sliding window size in candles (default: {DEFAULT_PERIOD})")
    parser.add_argument("--output", default=None, help="Output JSON cache file path")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without calling the API")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"Max concurrent API requests (default: {DEFAULT_CONCURRENCY})")
    parser.add_argument("--max-confidence-threshold", type=int, default=DEFAULT_MAX_CONFIDENCE_THRESHOLD,
                        help=f"Confidence %% threshold to clamp to 100 (default: {DEFAULT_MAX_CONFIDENCE_THRESHOLD})")
    parser.add_argument("--test-sample", action="store_true",
                        help="Print a sample window's formatted data and exit (no API calls)")
    return parser.parse_args()


def load_candles_from_sqlite(data_file, exchange, symbol, timeframes):
    """
    Read OHLCV data from the backtesting SQLite file.
    Returns dict: {timeframe: [(timestamp, candle_list), ...]} sorted by timestamp.
    Candle format in DB: JSON string [open_time, open, high, low, close, volume]
    """
    conn = sqlite3.connect(data_file)
    cursor = conn.cursor()
    candles_by_tf = {}
    for tf in timeframes:
        cursor.execute(
            "SELECT timestamp, candle FROM ohlcv "
            "WHERE exchange_name = ? AND symbol = ? AND time_frame = ? "
            "ORDER BY timestamp ASC",
            (exchange, symbol, tf),
        )
        rows = cursor.fetchall()
        parsed = []
        for ts, candle_json in rows:
            candle = json.loads(candle_json)
            parsed.append((ts, candle))
        candles_by_tf[tf] = parsed
        print(f"  {tf}: {len(parsed)} candles loaded")
    conn.close()
    return candles_by_tf


def build_sliding_windows(candles, period):
    """
    Build sliding windows of `period` candles.
    Each window yields (candle_open_time_of_last_candle, window_data).
    Window data is the list of candles stripped of open_time (matching OctoBot Full candle mode).
    """
    windows = []
    for i in range(period, len(candles) + 1):
        window_candles = candles[i - period:i]
        last_candle = window_candles[-1]
        candle_open_time = int(last_candle[1][0])  # open_time from candle data
        # Strip time value from each candle to match OctoBot's Full candle format
        stripped = [c[1][1:] for c in window_candles]  # remove open_time element
        windows.append((candle_open_time, stripped))
    return windows


def parse_prediction_side(cleaned_prediction):
    """Parse direction from prediction. down=+1 (sell), up=-1 (buy) per OctoBot convention."""
    if "down " in cleaned_prediction:
        return 1
    elif "up " in cleaned_prediction:
        return -1
    return 0


def parse_confidence(cleaned_prediction, max_confidence_threshold):
    """Extract confidence percentage from prediction text."""
    value = 30  # low confidence default
    if "%" in cleaned_prediction:
        percent_index = cleaned_prediction.index("%")
        bracket_index = (cleaned_prediction[:percent_index].rindex("{") + 1) \
            if "{" in cleaned_prediction[:percent_index] else 0
        try:
            value = float(cleaned_prediction[bracket_index:percent_index].split(" ")[-1])
        except ValueError:
            value = 30
    elif "high" in cleaned_prediction:
        value = 80
    elif "medium" in cleaned_prediction or "intermediate" in cleaned_prediction:
        value = 50
    elif "low" in cleaned_prediction:
        value = 30
    elif not cleaned_prediction:
        value = 0
    if value >= max_confidence_threshold:
        return 100
    return value


def compute_eval_note(prediction_text, max_confidence_threshold):
    """Parse a prediction string into an eval_note float."""
    cleaned = prediction_text.strip().replace("\n", "").replace(".", "").lower()
    direction = parse_prediction_side(cleaned)
    if direction == 0:
        return 0.0
    confidence = parse_confidence(cleaned, max_confidence_threshold)
    return direction * (confidence / 100)


def sanitize_floats(data):
    """Replace NaN/Infinity with 0.0 to produce valid JSON."""
    if isinstance(data, float):
        if math.isnan(data) or math.isinf(data):
            return 0.0
        return data
    if isinstance(data, list):
        return [sanitize_floats(v) for v in data]
    if isinstance(data, dict):
        return {k: sanitize_floats(v) for k, v in data.items()}
    return data


async def call_llm(client, model, preprompt, formatted_data, semaphore):
    """Call OpenAI-compatible API with the given prompt and data, with retry on rate limits."""
    max_retries = 5
    async with semaphore:
        for attempt in range(max_retries + 1):
            try:
                # Small delay between calls to spread out requests
                await asyncio.sleep(0.1)
                print(f"  [DEBUG] user msg ({len(formatted_data)} chars): {formatted_data[:200]}")
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": preprompt},
                        {"role": "user", "content": formatted_data},
                    ],
                    temperature=0,
                    max_tokens=50,
                )
                return response.choices[0].message.content
            except Exception as e:
                error_str = str(e)
                is_rate_limit = "429" in error_str or "rate" in error_str.lower()
                if is_rate_limit and attempt < max_retries:
                    # Try to extract wait time from error message
                    wait_match = re.search(r"try again in (\d+(?:\.\d+)?)\s*s", error_str, re.IGNORECASE)
                    if wait_match:
                        wait_time = float(wait_match.group(1))
                    else:
                        wait_match = re.search(r"try again in (\d+(?:\.\d+)?)\s*ms", error_str, re.IGNORECASE)
                        if wait_match:
                            wait_time = float(wait_match.group(1)) / 1000
                        else:
                            wait_time = 2.0
                    print(f"  [RATE LIMIT] attempt {attempt + 1}/{max_retries}, "
                          f"waiting {wait_time:.1f}s before retry...")
                    await asyncio.sleep(wait_time)
                    continue
                raise
        return ""


async def process_windows(windows, timeframe, model, client, cache, concurrency,
                          max_confidence_threshold, dry_run):
    """Process all windows for a timeframe, calling the LLM and storing results."""
    tf_cache = cache.setdefault(timeframe, {})
    to_process = [(cot, w) for cot, w in windows if str(cot) not in tf_cache]
    total = len(to_process)
    skipped = len(windows) - total
    if skipped > 0:
        print(f"  {timeframe}: skipping {skipped} already-cached, processing {total}")
    else:
        print(f"  {timeframe}: processing {total} windows")

    if total == 0 or dry_run:
        return

    semaphore = asyncio.Semaphore(concurrency)
    completed = 0
    start_time = time.time()

    async def process_one(candle_open_time, window_data):
        nonlocal completed
        try:
            sanitized = sanitize_floats(window_data)
            try:
                formatted_data = json.dumps(sanitized, allow_nan=False)
            except ValueError:
                sanitized = sanitize_floats(sanitized)
                formatted_data = json.dumps(sanitized, allow_nan=False)
            prediction = await call_llm(
                client, model, PREPROMPT, formatted_data, semaphore
            )
            if prediction:
                eval_note = compute_eval_note(prediction, max_confidence_threshold)
                tf_cache[str(candle_open_time)] = {
                    "eval_note": eval_note,
                    "prediction": prediction.strip(),
                    "candle_open_time": candle_open_time,
                }
            else:
                # Truly empty response after all retries — store neutral
                print(f"  [WARNING] {timeframe} candle_open_time={candle_open_time}: "
                      f"empty response after retries, storing neutral result")
                tf_cache[str(candle_open_time)] = {
                    "eval_note": 0,
                    "prediction": "empty",
                    "candle_open_time": candle_open_time,
                }
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "rate" in error_str.lower()
            if is_rate_limit:
                # Don't store neutral for rate limit errors — leave uncached for retry
                print(f"  [ERROR] {timeframe} candle_open_time={candle_open_time}: "
                      f"rate limit exhausted ({type(e).__name__}: {e}), skipping (will retry next run)")
            else:
                print(f"  [WARNING] {timeframe} candle_open_time={candle_open_time}: "
                      f"error ({type(e).__name__}: {e}), storing neutral result")
                tf_cache[str(candle_open_time)] = {
                    "eval_note": 0,
                    "prediction": f"error: {e}",
                    "candle_open_time": candle_open_time,
                }
        completed += 1
        if completed % 10 == 0 or completed == total:
            elapsed = time.time() - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            remaining = (total - completed) / rate if rate > 0 else 0
            print(f"  {timeframe}: {completed}/{total} "
                  f"({completed * 100 // total}%) - ETA: {remaining:.0f}s")

    tasks = [process_one(cot, w) for cot, w in to_process]
    await asyncio.gather(*tasks)


async def main():
    from openai import AsyncOpenAI

    args = parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key and not args.base_url:
        print("Warning: No API key provided. Set --api-key or OPENAI_API_KEY env var.")
        if not args.dry_run and not args.test_sample:
            sys.exit(1)

    client = AsyncOpenAI(
        api_key=api_key or "unused",
        base_url=args.base_url.rstrip("/") + "/" if args.base_url else None,
    )

    output_path = args.output or f"gpt_signals_cache_{args.exchange}_{args.symbol.replace('/', '_')}.json"

    print(f"Data file: {args.data_file}")
    print(f"Model: {args.model}")
    print(f"Symbol: {args.symbol}")
    print(f"Exchange: {args.exchange}")
    print(f"Timeframes: {args.timeframes}")
    print(f"Period: {args.period}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Max confidence threshold: {args.max_confidence_threshold}%")
    print(f"Output: {output_path}")
    print()

    # Load existing cache for resume support
    cache = {}
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            cache = json.load(f)
        print(f"Loaded existing cache from {output_path}")

    print("Loading candles from SQLite...")
    candles_by_tf = load_candles_from_sqlite(args.data_file, args.exchange, args.symbol, args.timeframes)

    total_windows = 0
    windows_by_tf = {}
    for tf, candles in candles_by_tf.items():
        windows = build_sliding_windows(candles, args.period)
        windows_by_tf[tf] = windows
        total_windows += len(windows)

    if args.test_sample:
        for tf, windows in windows_by_tf.items():
            if windows:
                cot, window_data = windows[0]
                sanitized = sanitize_floats(window_data)
                formatted = json.dumps(sanitized)
                has_bad = any(
                    math.isnan(v) or math.isinf(v)
                    for row in window_data for v in row if isinstance(v, float)
                )
                print(f"\n=== Sample window: {tf} (candle_open_time={cot}) ===")
                print(f"  Raw candles: {len(window_data)} rows, first row: {window_data[0]}")
                print(f"  Contains NaN/Inf: {has_bad}")
                print(f"  Sanitized first row: {sanitized[0]}")
                print(f"  JSON length: {len(formatted)} chars")
                print(f"  JSON preview (first 300 chars):\n{formatted[:300]}")
        print("\n[TEST] Done. No API calls made.")
        return

    already_cached = sum(
        sum(1 for cot, _ in windows if str(cot) in cache.get(tf, {}))
        for tf, windows in windows_by_tf.items()
    )
    to_process = total_windows - already_cached

    print(f"\nTotal windows: {total_windows}")
    print(f"Already cached: {already_cached}")
    print(f"To process: {to_process}")

    if args.dry_run:
        print("\n[DRY RUN] Would process the above windows. Exiting.")
        return

    if to_process == 0:
        print("\nNothing to process. Cache is complete.")
        return

    if not args.yes:
        answer = input(f"\nProceed with {to_process} API calls? [y/N] ")
        if answer.lower() not in ("y", "yes"):
            print("Aborted.")
            return

    print("\nProcessing...")
    for tf, windows in windows_by_tf.items():
        await process_windows(
            windows, tf, args.model, client, cache,
            args.concurrency, args.max_confidence_threshold, args.dry_run,
        )
        # Save after each timeframe for incremental progress
        with open(output_path, "w") as f:
            json.dump(cache, f, indent=2)
        print(f"  Cache saved to {output_path}")

    print(f"\nDone. Cache saved to {output_path}")
    print(f"Total entries: {sum(len(v) for v in cache.values())}")


if __name__ == "__main__":
    asyncio.run(main())
