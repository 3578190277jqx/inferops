import argparse
from pathlib import Path

from inferops.log_evidence import LogScope, analyze_rate_limit, normalize_lab_logs


def main() -> None:
    parser = argparse.ArgumentParser(description="按请求 ID 和时间窗分析 JSONL 中的 429 来源")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--log-format", choices=("normalized", "lab"), default="normalized")
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--window-start", required=True)
    parser.add_argument("--window-end", required=True)
    args = parser.parse_args()
    try:
        scope = LogScope(
            request_id=args.request_id, window_start=args.window_start, window_end=args.window_end,
        )
        with args.log.open(encoding="utf-8-sig") as logs:
            records = normalize_lab_logs(logs) if args.log_format == "lab" else logs
            finding = analyze_rate_limit(records, scope)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(finding.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
