"""
Signal cache loader for GPTEvaluator backtesting.

Loads pre-generated GPT signal predictions from JSON cache files,
providing lookup by timeframe and candle open time.
"""
import json
import os


DEFAULT_CACHE_DIR = "/octobot/user/backtesting/gpt_signals_cache"


class SignalCacheLoader:
    def __init__(self, logger=None):
        self.cache = {}
        self.loaded = False
        self.file_path = None
        self.hits = 0
        self.misses = 0
        self.logger = logger

    def load(self, file_path):
        """Load a JSON signal cache file. Returns True on success."""
        try:
            with open(file_path, "r") as f:
                self.cache = json.load(f)
            self.loaded = True
            self.file_path = file_path
            total = sum(len(v) for v in self.cache.values())
            if self.logger:
                self.logger.info(
                    f"Signal cache loaded from {file_path}: "
                    f"{len(self.cache)} timeframes, {total} entries"
                )
            return True
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            if self.logger:
                self.logger.warning(f"Failed to load signal cache from {file_path}: {e}")
            self.loaded = False
            return False

    def lookup(self, time_frame, candle_open_time):
        """
        Look up an eval_note by timeframe and candle open time.
        Returns the eval_note float or None if not found.
        """
        if not self.loaded:
            return None
        tf_str = str(time_frame)
        tf_cache = self.cache.get(tf_str)
        if tf_cache is None:
            self.misses += 1
            return None
        key = str(int(candle_open_time))
        entry = tf_cache.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry.get("eval_note")

    def get_stats(self):
        """Return hit/miss statistics."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate": hit_rate,
        }

    @staticmethod
    def find_cache_file(symbol=None, exchange=None, cache_dir=None, logger=None):
        """
        Auto-discover a cache file in the default or specified directory.
        Looks for files matching the symbol/exchange pattern, or returns the
        first .json file found.
        """
        search_dir = cache_dir or DEFAULT_CACHE_DIR
        if logger:
            logger.info(f"Looking for GPT signal cache in: {search_dir}")
        if not os.path.isdir(search_dir):
            if logger:
                logger.warning(f"Cache directory does not exist: {search_dir}")
            return None

        json_files = [f for f in os.listdir(search_dir) if f.endswith(".json")]
        if not json_files:
            return None

        # Try to match by symbol and exchange
        if symbol or exchange:
            symbol_part = symbol.replace("/", "_") if symbol else None
            for f in json_files:
                match = True
                if symbol_part and symbol_part not in f:
                    match = False
                if exchange and exchange not in f:
                    match = False
                if match:
                    return os.path.join(search_dir, f)

        # Fall back to first json file
        return os.path.join(search_dir, json_files[0])
